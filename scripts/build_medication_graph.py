"""Link registry ingredients, DDInter pairs and pending ClinicalTrials evidence.

No interaction or clinical conclusion is inferred from study co-mentions.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ROUTE_SUFFIX = re.compile(r'\s*\((ophthalmic|topical|topiclal|nasal|otic)\)\s*$', re.I)
SPECIAL_SUFFIX = re.compile(r'\s*\((liposomal|liposome|protein-bound|lipid complex|cholesteryl sulfate)\)\s*$', re.I)
COMPLEX = re.compile(r'vaccine|toxoid|immunoglob|dialys|dialyt|electrolyt|parenteral nutrition|combination|comination|purified|inactivated|whole cell|multienzyme|vitamin b.complex|human/thrombin', re.I)


def normalize(value):
    # English ingredient labels: preserve all letters, digits and qualifiers.
    return ' '.join(re.findall(r'[a-z0-9]+', value.casefold()))


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()[:20]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def split_ingredients(value):
    """Split explicit lists, preserving parenthetical qualifiers/descriptors."""
    value = value.replace('\\t', ' ').strip()
    if COMPLEX.search(value):
        return [value], 'complex_description_requires_review'
    components, current, depth = [], [], 0
    for char in value:
        if char in '([':
            depth += 1
        elif char in ')]':
            depth -= 1
            if depth < 0:
                return [value], 'unbalanced_description_requires_review'
        if char in ',;+/' and depth == 0:
            components.append(''.join(current).strip())
            current = []
        else:
            current.append(char)
    components.append(''.join(current).strip())
    if depth or any(not component for component in components):
        return [value], 'unbalanced_description_requires_review'
    # Do not turn descriptive commas into assertions about substances.
    if any(normalize(c) in {'human', 'plain', 'normal', 'concentrates', 'solutions', 'hydrate'} for c in components):
        return [value], 'complex_description_requires_review'
    return list(dict.fromkeys(components)), 'explicit_components' if len(components) > 1 else 'single_ingredient'


def infer_route(form, atc):
    text = form.casefold()
    atc = atc.strip().upper()
    if 'око' in text and ('уво' in text or 'уш' in text):
        return 'multiple_local_routes'
    rules = [('ophthalmic', ('око', 'очн')), ('otic', ('уво', 'ушн')),
             ('nasal', ('нос', 'назал')), ('vaginal', ('вагин', 'вагит')),
             ('inhaled', ('инхал', 'небулиз', 'ендотрахе', 'интратрахе')),
             ('transdermal', ('трансдермал',)), ('rectal', ('ректал', 'супозит')),
             ('oromucosal', ('уста', 'грло', 'гингив', 'гаргара', 'усни', 'пастил', 'шмукање')),
             ('topical', ('кожа', 'крем', 'маст', 'лосион', 'шампон'))]
    route = next((r for r, words in rules if any(word in text for word in words)), None)
    if route is None and text.strip() == 'гел':
        route = 'topical'
    if route is None and any(word in text for word in ('таблет', 'капсул', 'перорал', 'сируп', 'инјек', 'инфуз', 'парентерал', 'имплант', 'сублингвал')):
        route = 'systemic'
    # Oral/enteral solid forms without an explicit route word: granules (incl. gastro-resistant, effervescent,
    # prolonged-release), effervescent powders, a bare "powder" (e.g. cold/flu sachets) and intestinal gel.
    # Dialysis, irrigation, intra-articular, spray, gas and intrauterine forms deliberately stay 'unknown'.
    if route is None and (any(word in text for word in ('гранул', 'шумлив', 'интестинал')) or text.strip() == 'прашок'):
        route = 'systemic'
    atc_route = 'ophthalmic' if atc.startswith('S01') else 'otic' if atc.startswith('S02') else None
    if atc_route and route and route != atc_route:
        return 'route_conflict_requires_review'
    return route or atc_route or 'unknown'


class DrugResolver:
    def __init__(self, drugs, alias_records):
        self.drugs = {row['drug_id']: row for row in drugs}
        self.by_base = defaultdict(set)
        self.by_full = defaultdict(set)
        self.aliases = defaultdict(set)
        self.alias_sources = defaultdict(set)
        self.special_bases = set()
        for row in self.drugs.values():
            name = row['drug_name']
            route_match = ROUTE_SUFFIX.search(name)
            special = SPECIAL_SUFFIX.search(name)
            row['source_route'] = (route_match.group(1).lower().replace('topiclal', 'topical') if route_match else 'unspecified')
            row['base_name'] = ROUTE_SUFFIX.sub('', name)
            self.by_full[normalize(name)].add(row['drug_id'])
            self.by_base[normalize(row['base_name'])].add(row['drug_id'])
            if special:
                self.special_bases.add(normalize(SPECIAL_SUFFIX.sub('', name)))
        for row in alias_records:
            a, b = normalize(row['registry_ingredient']), normalize(row['sider_ingredient'])
            self.aliases[a].add(b)
            self.aliases[b].add(a)
            self.alias_sources[a].add(row['source_url'])
            self.alias_sources[b].add(row['source_url'])

    def candidates(self, value):
        key = normalize(value)
        direct = self.by_base.get(key, set()) | self.by_full.get(key, set())
        aliases = set().union(*(self.by_base.get(alias, set()) | self.by_full.get(alias, set())
                                for alias in self.aliases.get(key, set()))) if self.aliases.get(key) else set()
        return direct | aliases, direct

    def resolve_product(self, value, route, parse_status):
        ids, direct = self.candidates(value)
        result = {'ddinter_id': '', 'accepted': 0, 'match_status': 'Unmatched',
                  'match_evidence': 'no_identity_candidate', 'candidate_ids': '|'.join(sorted(ids)),
                  'alias_source_urls': '|'.join(sorted(self.alias_sources.get(normalize(value), set()))),
                  'source_route': '', 'formulation_validated': 0}
        if parse_status.endswith('requires_review'):
            result.update(match_status='Ambiguous match', match_evidence=parse_status)
            return result
        if not ids:
            return result
        if normalize(value) in self.special_bases:
            result.update(match_status='Ambiguous match', match_evidence='source_has_special_formulation_variants')
            return result
        compatible = {drug for drug in ids if self.drugs[drug]['source_route'] == route}
        if route == 'systemic':
            compatible = {drug for drug in ids if self.drugs[drug]['source_route'] == 'unspecified'}
        if len(compatible) == 1:
            selected = next(iter(compatible))
            result.update(ddinter_id=selected, accepted=1,
                          match_status='Exact match' if selected in direct else 'Probable match',
                          match_evidence='complete_name_and_route' if selected in direct else 'documented_alias_and_route',
                          source_route=self.drugs[selected]['source_route'])
        else:
            result.update(match_status='Ambiguous match', match_evidence=(
                'multiple_route_compatible_candidates' if len(compatible) > 1 else 'route_unverified_or_incompatible'))
        return result

    def resolve_mention(self, value):
        ids, direct = self.candidates(value)
        # A plain name cannot distinguish source route variants. Preserve these
        # as candidates but do not choose a systemic entry by default.
        if len(ids) != 1 or normalize(value) in self.special_bases:
            return ids, '', 'ambiguous_route_or_identity'
        selected = next(iter(ids))
        return ids, selected, 'exact_name' if selected in direct else 'documented_alias'


class MentionFinder:
    def __init__(self, resolver):
        self.resolver = resolver
        self.trie = {}
        for name in set(resolver.by_full) | set(resolver.by_base) | set(resolver.aliases):
            if len(name) < 4:
                continue
            node = self.trie
            for token in name.split():
                node = node.setdefault(token, {})
            node[''] = name

    def find(self, text):
        tokens = list(re.finditer(r'[A-Za-z0-9]+', text))
        pos = 0
        while pos < len(tokens):
            node, cursor, best = self.trie, pos, None
            while cursor < len(tokens) and tokens[cursor].group().casefold() in node:
                node = node[tokens[cursor].group().casefold()]
                cursor += 1
                if '' in node:
                    best = (cursor, node[''])
            if best:
                end, name = best
                start_char, end_char = tokens[pos].start(), tokens[end-1].end()
                # Separators must be name punctuation, not arbitrary prose.
                fragment = text[start_char:end_char]
                if not re.search(r'[\n;:!?]', fragment):
                    yield start_char, end_char, fragment, name
                pos = end
            else:
                pos += 1


def trial_fields(study):
    p = study['protocolSection']
    identity = p['identificationModule']
    for key in ('briefTitle', 'officialTitle'):
        if identity.get(key):
            yield f'/protocolSection/identificationModule/{key}', 'title', identity[key], []
    description = p.get('descriptionModule', {})
    for key in ('briefSummary', 'detailedDescription'):
        if description.get(key):
            yield f'/protocolSection/descriptionModule/{key}', key, description[key], []
    for i, intervention in enumerate(p.get('armsInterventionsModule', {}).get('interventions', [])):
        if intervention.get('type') not in ('DRUG', 'BIOLOGICAL'):
            continue
        for key in ('name', 'description'):
            if intervention.get(key):
                yield f'/protocolSection/armsInterventionsModule/interventions/{i}/{key}', 'intervention', intervention[key], intervention.get('armGroupLabels', [])
    # Eligibility, references, baseline values and adverse-event names are not
    # scanned: mentions there do not establish administered study drugs.


def write_csv(path, rows, columns=None):
    columns = columns or (list(rows[0]) if rows else [])
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def sql_table(db, name, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_sql(name, db, if_exists='replace', index=False)


def build(root=ROOT):
    from scripts.download_clinicaltrials import screen_record

    processed, graph_dir = root / 'data/processed', root / 'data/processed/knowledge_graph'
    graph_dir.mkdir(parents=True, exist_ok=True)
    for directory in ('data/intermediate', 'data/previews', 'reports'):
        (root / directory).mkdir(parents=True, exist_ok=True)
    registry_path = root / 'data/raw/macedonian/lekovi.csv'
    ddi_path = processed / 'ddi_interactions.csv'
    aliases_path = root / 'config/ingredient_aliases.json'
    study_index_path = processed / 'clinicaltrials_study_index.csv'
    ddi = pd.read_csv(ddi_path, dtype=str, keep_default_na=False)
    if ddi.pair_id.duplicated().any():
        raise ValueError('Conflicting/multiple DDInter records per pair require review before graph construction')
    aliases = json.loads(aliases_path.read_text())
    names = {}
    for row in ddi.to_dict('records'):
        for letter in ('a', 'b'):
            drug, name = row[f'drug_{letter}_id'], row[f'drug_{letter}_name']
            if drug in names and names[drug] != name:
                raise ValueError(f'Conflicting DDInter names: {drug}')
            names[drug] = name
    resolver = DrugResolver([{'drug_id': drug, 'drug_name': name} for drug, name in sorted(names.items())], aliases)
    finder = MentionFinder(resolver)
    with registry_path.open(encoding='utf-8', newline='') as handle:
        registry = list(csv.DictReader(handle))
    products, components, candidates, ingredients = [], [], [], {}
    drug_products = defaultdict(set)
    for number, raw in enumerate(registry, 1):
        pid = f'MKROW{number:06d}'
        route = infer_route(raw['pharmacy_form'], raw['code'])
        parts, parse_status = split_ingredients(raw['generic_name_multiple'])
        accepted_count = 0
        for idx, component in enumerate(parts, 1):
            ingredient_key = normalize(component) or component.casefold()
            ingredient_id = 'ingredient:' + digest(ingredient_key + '|' + route)
            ingredient_type = 'RegistryIngredientDescription' if parse_status.endswith('requires_review') else 'RegistryIngredient'
            ingredients[ingredient_id] = {'id': ingredient_id, 'type': ingredient_type,
                'label': component, 'normalized_name': normalize(component), 'route_context': route}
            match = resolver.resolve_product(component, route, parse_status)
            accepted_count += match['accepted']
            record = {'product_id': pid, 'component_index': idx, 'ingredient_id': ingredient_id,
                      'ingredient_label': component, 'normalized_ingredient': normalize(component),
                      'product_route': route, 'parse_status': parse_status, **match}
            components.append(record)
            if match['accepted']:
                drug_products[match['ddinter_id']].add(pid)
            for candidate in match['candidate_ids'].split('|') if match['candidate_ids'] else []:
                candidates.append({'product_id': pid, 'component_index': idx, 'ingredient_label': component,
                    'ddinter_id': candidate, 'ddinter_name': names[candidate],
                    'source_route': resolver.drugs[candidate]['source_route'], 'product_route': route,
                    'accepted': int(match['accepted'] and match['ddinter_id'] == candidate),
                    'review_reason': match['match_evidence']})
        coverage = 'Complete' if accepted_count == len(parts) else 'Partial' if accepted_count else 'Unmapped'
        products.append({'product_id': pid, 'source_csv_row': number + 1, **raw, 'route_context': route,
                         'component_parse_status': parse_status, 'component_count': len(parts),
                         'mapped_component_count': accepted_count, 'mapping_coverage': coverage,
                         'formulation_validated': 0})
    domestic = []
    domestic_by_pair = {}
    for row in ddi.to_dict('records'):
        if row['drug_a_id'] in drug_products and row['drug_b_id'] in drug_products:
            record = {**row, 'interaction_id': 'interaction:' + digest(row['pair_id']),
                      'mapped_product_a_count': len(drug_products[row['drug_a_id']]),
                      'mapped_product_b_count': len(drug_products[row['drug_b_id']]),
                      'evidence_status': 'source_reported_ddi', 'study_candidate_count': 0}
            domestic.append(record)
            domestic_by_pair[row['pair_id']] = record
    print(f'Registry: {len(products)} products, {len(drug_products)} accepted DDInter entities, {len(domestic)} local ingredient-pair interactions', flush=True)
    with study_index_path.open(encoding='utf-8', newline='') as handle:
        study_index = list(csv.DictReader(handle))
    snapshot_summary = json.loads((root / 'reports/clinicaltrials_summary.json').read_text())
    clinical_manifest = (root / snapshot_summary['raw_records_directory']).parent / 'record_manifest.json'
    expected_records = {entry['nct_id']: entry for entry in json.loads(clinical_manifest.read_text())}
    studies, mentions, evidence = [], [], []
    study_drugs = defaultdict(set)
    for study_no, row in enumerate(study_index, 1):
        path = root / row['record_path']
        expected = expected_records[row['nct_id']]
        if expected['path'] != row['record_path'] or sha256(path) != expected['sha256']:
            raise ValueError(f'Study provenance mismatch: {row["nct_id"]}')
        study = json.loads(path.read_text(encoding='utf-8'))
        if study.get('hasResults') is not True or not study.get('resultsSection'):
            raise ValueError(f'Study lacks posted results: {row["nct_id"]}')
        nct = study['protocolSection']['identificationModule']['nctId']
        if nct != row['nct_id']:
            raise ValueError('NCT identity does not agree with its index')
        tier, _ = screen_record(study)
        studies.append({'nct_id': nct, 'study_title': row['study_title'], 'study_url': row['study_url'],
                        'record_path': row['record_path'], 'screening_tier': tier,
                        'has_posted_results': 1, 'review_status': 'pending'})
        fields_by_drug = defaultdict(set)
        arms_by_drug = defaultdict(set)
        source_fields = {}
        for pointer, kind, text, arms in trial_fields(study):
            source_fields[pointer] = (kind, text)
            for start, end, fragment, matched_name in finder.find(text):
                ids, selected, method = resolver.resolve_mention(matched_name)
                mentions.append({'nct_id': nct, 'field_path': pointer, 'field_kind': kind,
                    'start_char': start, 'end_char': end, 'matched_text': fragment,
                    'normalized_name': matched_name, 'ddinter_id': selected,
                    'candidate_ids': '|'.join(sorted(ids)), 'identity_resolution': method,
                    'accepted_identity': int(bool(selected)), 'arm_labels': json.dumps(arms),
                    'context_excerpt': text[max(0, start-100):min(len(text), end+100)],
                    'record_path': row['record_path'], 'review_status': 'pending'})
                if selected:
                    fields_by_drug[selected].add(pointer)
                    study_drugs[nct].add(selected)
                    if kind == 'intervention':
                        arms_by_drug[selected].update(arms)
        if tier != 'search_only_requires_relevance_review':
            eligible = sorted(set(fields_by_drug) & set(drug_products))
            pk_indices = []
            for i, outcome in enumerate(study['resultsSection'].get('outcomeMeasuresModule', {}).get('outcomeMeasures', [])):
                if re.search(r'\bAUC\b|\bCmax\b|area under|pharmacokinetic|clearance|bioavailability',
                             outcome.get('title', '') + ' ' + outcome.get('description', ''), re.I):
                    pk_indices.append(i)
            for first, second in itertools.combinations(eligible, 2):
                pair = '|'.join(sorted((first, second)))
                if pair not in domestic_by_pair:
                    continue
                shared = sorted(fields_by_drug[first] & fields_by_drug[second])
                shared_arms = sorted(arms_by_drug[first] & arms_by_drug[second])
                if not shared and not shared_arms:
                    continue
                if shared_arms:
                    basis = 'both_named_in_same_arm_interventions'
                elif any(source_fields[p][0] == 'title' for p in shared):
                    basis = 'both_named_in_study_title'
                elif any(source_fields[p][0] == 'intervention' for p in shared):
                    basis = 'both_named_in_same_intervention_field'
                else:
                    basis = 'both_named_in_same_narrative_field'
                evidence.append({'evidence_id': 'evidence:' + digest(nct + '|' + pair),
                    'nct_id': nct, 'pair_id': pair, 'interaction_id': domestic_by_pair[pair]['interaction_id'],
                    'drug_a_id': first, 'drug_a_name': names[first], 'drug_b_id': second, 'drug_b_name': names[second],
                    'link_type': 'CANDIDATE_EVIDENCE_FOR', 'link_basis': basis,
                    'shared_field_paths': json.dumps(shared), 'shared_arm_labels': json.dumps(shared_arms),
                    'study_level_pk_outcome_indices': json.dumps(pk_indices),
                    'pk_outcome_indices_are_pair_specific': 0,
                    'result_section_pointer': '/resultsSection', 'record_path': row['record_path'],
                    'study_url': row['study_url'], 'screening_tier': tier,
                    'review_status': 'pending', 'supports_interaction': 'not_assessed',
                    'supports_source_severity': 'not_assessed'})
                domestic_by_pair[pair]['study_candidate_count'] += 1
        if study_no % 500 == 0:
            print(f'Screened {study_no}/{len(study_index)} study records', flush=True)
    component_cols = list(components[0])
    mention_cols = ['nct_id','field_path','field_kind','start_char','end_char','matched_text','normalized_name','ddinter_id','candidate_ids','identity_resolution','accepted_identity','arm_labels','context_excerpt','record_path','review_status']
    evidence_cols = ['evidence_id','nct_id','pair_id','interaction_id','drug_a_id','drug_a_name','drug_b_id','drug_b_name','link_type','link_basis','shared_field_paths','shared_arm_labels','study_level_pk_outcome_indices','pk_outcome_indices_are_pair_specific','result_section_pointer','record_path','study_url','screening_tier','review_status','supports_interaction','supports_source_severity']
    write_csv(processed / 'ddi_product_mapping.csv', products)
    write_csv(processed / 'ddi_product_ingredients.csv', components, component_cols)
    write_csv(processed / 'ddi_mapping_candidates.csv', candidates)
    write_csv(processed / 'ddi_product_review_required.csv', [p for p in products if p['mapping_coverage'] != 'Complete'], list(products[0]))
    write_csv(processed / 'ddi_registry_interactions.csv', domestic)
    write_csv(processed / 'ddi_study_drug_mentions.csv.gz', mentions, mention_cols)
    write_csv(processed / 'ddi_study_pair_evidence.csv', evidence, evidence_cols)
    write_csv(root / 'data/previews/ddi_registry_interactions_preview.csv', domestic[:1000], list(domestic[0]) if domestic else [])
    write_csv(root / 'data/previews/ddi_study_pair_evidence_preview.csv', evidence[:100], evidence_cols)
    db_path = root / 'data/intermediate/medication_kg.sqlite'
    with sqlite3.connect(db_path) as db:
        for name, records, columns in [('products', products, None), ('drugs', list(resolver.drugs.values()), None),
              ('product_ingredients', components, component_cols), ('mapping_candidates', candidates, None),
              ('registry_interactions', domestic, None), ('studies', studies, None),
              ('study_drug_mentions', mentions, mention_cols), ('study_pair_evidence', evidence, evidence_cols)]:
            sql_table(db, name, records, columns)
        db.executescript('''CREATE INDEX IF NOT EXISTS component_product ON product_ingredients(product_id, accepted);
        CREATE INDEX IF NOT EXISTS interaction_pair ON registry_interactions(drug_a_id,drug_b_id);
        CREATE INDEX IF NOT EXISTS evidence_pair ON study_pair_evidence(pair_id);
        CREATE INDEX IF NOT EXISTS mention_nct ON study_drug_mentions(nct_id);''')
        if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('SQLite integrity check failed')
    graph_manifest = export_graph(graph_dir, products, ingredients, resolver.drugs, domestic, studies, components, mentions, evidence)
    sources = [{'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size, 'sha256': sha256(path)}
               for path in [registry_path, ddi_path, aliases_path, study_index_path, root / 'scripts/build_medication_graph.py']]
    sources.append({'path': clinical_manifest.relative_to(root).as_posix(), 'bytes': clinical_manifest.stat().st_size, 'sha256': sha256(clinical_manifest)})
    summary = {'products': len(products), 'product_mapping_coverage': dict(Counter(p['mapping_coverage'] for p in products)),
        'complete_coverage_percent': round(100 * sum(p['mapping_coverage'] == 'Complete' for p in products) / len(products), 2),
        'components': len(components), 'accepted_component_mappings': sum(c['accepted'] for c in components),
        'component_match_status': dict(Counter(c['match_status'] for c in components)),
        'component_review_reasons': dict(Counter(c['match_evidence'] for c in components if not c['accepted'])),
        'ddinter_entities_with_accepted_products': len(drug_products), 'registry_ingredient_pair_interactions': len(domestic),
        'source_interaction_severity_distribution': dict(Counter(d['severity'] for d in domestic)),
        'studies_processed': len(studies), 'drug_mention_occurrences': len(mentions),
        'accepted_study_drug_mentions': sum(m['accepted_identity'] for m in mentions),
        'candidate_study_pair_links': len(evidence), 'studies_linked_to_local_interactions': len({e['nct_id'] for e in evidence}),
        'local_interactions_with_candidate_studies': len({e['pair_id'] for e in evidence}),
        'study_pair_link_basis': dict(Counter(e['link_basis'] for e in evidence)),
        'confirmed_study_support_links': 0, 'all_study_links_require_review': True,
        'clinicaltrials_snapshot': snapshot_summary['snapshot'], 'graph': graph_manifest,
        'source_files': sources,
        'limitations': ['No fuzzy names, salt stripping, inferred synonyms or ATC-only identity matching',
                       'Unresolved routes and special formulations stay unaccepted',
                       'Complete mapping means all parsed components mapped, not clinical formulation validation',
                       'Only downloaded DDInter pairs with both endpoints mapped are in the local graph',
                       'Study co-mentions and shared arm labels are candidate evidence, not confirmed DDI results',
                       'No personalized safety decision or SAFE_WITH edges are generated']}
    (root / 'reports/medication_kg_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


def export_graph(directory, products, ingredients, drugs, interactions, studies, components, mentions, evidence):
    """Bounded-size JSONL parts: one JSON object per line, no giant graph file."""
    files, counts = [], Counter()
    handles = {}
    def emit(kind, value):
        if counts[kind] % 5000 == 0:
            if kind in handles:
                handles[kind].close()
            name = f'{kind}_{counts[kind] // 5000 + 1:04d}.jsonl'
            handles[kind] = (directory / name).open('w', encoding='utf-8')
            files.append(name)
        handles[kind].write(json.dumps(value, ensure_ascii=False) + '\n')
        counts[kind] += 1
    def edge(source, target, relation, **attrs):
        emit('edges', {'source': source, 'target': target, 'type': relation, **attrs})
    try:
        for source, label in [('registry', 'Supplied Macedonian registry snapshot'), ('ddinter', 'DDInter 2.0 published downloads'), ('clinicaltrials', 'ClinicalTrials.gov posted-results snapshot')]:
            emit('nodes', {'id': 'source:' + source, 'type': 'DataSource', 'label': label})
        for product in products:
            emit('nodes', {'id': 'product:' + product['product_id'], 'type': 'PharmaceuticalProduct', **product})
            edge('product:' + product['product_id'], 'source:registry', 'FROM_SOURCE')
        for ingredient in ingredients.values():
            emit('nodes', ingredient)
        for drug in drugs.values():
            emit('nodes', {'id': 'drug:' + drug['drug_id'], 'type': 'DDInterDrug', **drug})
        seen_mappings = set()
        for component in components:
            relation = ('HAS_INGREDIENT_DESCRIPTION' if component['parse_status'].endswith('requires_review') else 'CONTAINS_INGREDIENT')
            edge('product:' + component['product_id'], component['ingredient_id'], relation,
                 parse_status=component['parse_status'], component_index=component['component_index'])
            key = component['ingredient_id'], component['ddinter_id']
            if component['accepted'] and key not in seen_mappings:
                edge(component['ingredient_id'], 'drug:' + component['ddinter_id'], 'MAPS_TO_DDINTER_DRUG',
                     match_status=component['match_status'], match_evidence=component['match_evidence'],
                     formulation_validated=False, alias_source_urls=component['alias_source_urls'])
                seen_mappings.add(key)
        for interaction in interactions:
            emit('nodes', {'id': interaction['interaction_id'], 'type': 'DrugInteraction', **interaction})
            for side in ('a', 'b'):
                edge(interaction['interaction_id'], 'drug:' + interaction[f'drug_{side}_id'], 'INVOLVES_DRUG')
            edge(interaction['interaction_id'], 'source:ddinter', 'FROM_SOURCE')
        for study in studies:
            emit('nodes', {'id': 'study:' + study['nct_id'], 'type': 'ClinicalStudy', **study})
            edge('study:' + study['nct_id'], 'source:clinicaltrials', 'FROM_SOURCE')
        grouped_mentions = defaultdict(set)
        for mention in mentions:
            if mention['accepted_identity']:
                grouped_mentions[mention['nct_id'], mention['ddinter_id']].add(mention['field_path'])
        for (nct, drug), paths in sorted(grouped_mentions.items()):
            edge('study:' + nct, 'drug:' + drug, 'MENTIONS_DRUG', field_paths=sorted(paths),
                 review_status='pending', administration_confirmed=False)
        for item in evidence:
            edge('study:' + item['nct_id'], item['interaction_id'], 'CANDIDATE_EVIDENCE_FOR', **item)
    finally:
        for handle in handles.values():
            handle.close()
    for path in directory.glob('*.jsonl'):
        if path.name not in files:
            path.unlink()
    manifest = {'node_count': counts['nodes'], 'edge_count': counts['edges'], 'records_per_part': 5000,
                'files': [{'file': name, 'bytes': (directory / name).stat().st_size, 'sha256': sha256(directory / name)} for name in files]}
    (directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    # Support both `python -m scripts...` and direct invocation from any cwd.
    import sys
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    build(parser.parse_args().root.resolve())
