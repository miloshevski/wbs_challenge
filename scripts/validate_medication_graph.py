"""Validate the generated graph, source identities and study text references."""
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from build_medication_graph import sha256

ROOT = Path(__file__).resolve().parents[1]


def pointer(document, path):
    value = document
    for key in path.strip('/').split('/'):
        key = key.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def validate():
    summary = json.loads((ROOT / 'reports/medication_kg_summary.json').read_text())
    checks = {}
    for entry in summary['source_files']:
        path = ROOT / entry['path']
        checks['source_hash:' + entry['path']] = path.stat().st_size == entry['bytes'] and sha256(path) == entry['sha256']
    with sqlite3.connect(ROOT / 'data/intermediate/medication_kg.sqlite') as db:
        db.row_factory = sqlite3.Row
        queries = {
            'one_product_node_per_registry_row': '''SELECT COUNT(*) FROM (SELECT product_id FROM products GROUP BY product_id HAVING COUNT(*)<>1)''',
            'component_counts_agree_with_product_coverage': '''SELECT COUNT(*) FROM products p JOIN
              (SELECT product_id,COUNT(*) components,SUM(accepted) mapped FROM product_ingredients GROUP BY product_id) c USING(product_id)
              WHERE p.component_count<>c.components OR p.mapped_component_count<>c.mapped
              OR (p.mapping_coverage='Complete' AND c.components<>c.mapped)
              OR (p.mapping_coverage='Partial' AND NOT (c.mapped>0 AND c.mapped<c.components))
              OR (p.mapping_coverage='Unmapped' AND c.mapped<>0)''',
            'accepted_components_have_known_unique_drug_entities': '''SELECT COUNT(*) FROM product_ingredients c
              LEFT JOIN drugs d ON d.drug_id=c.ddinter_id WHERE c.accepted=1 AND
              (d.drug_id IS NULL OR c.match_status NOT IN ('Exact match','Probable match'))''',
            'unresolved_components_never_select_a_drug': '''SELECT COUNT(*) FROM product_ingredients WHERE accepted=0 AND ddinter_id<>'' ''',
            'accepted_component_routes_are_compatible': '''SELECT COUNT(*) FROM product_ingredients c JOIN drugs d ON d.drug_id=c.ddinter_id
              WHERE c.accepted=1 AND NOT ((c.product_route='systemic' AND d.source_route='unspecified') OR c.product_route=d.source_route)''',
            'complex_descriptions_never_accepted': '''SELECT COUNT(*) FROM product_ingredients WHERE accepted=1 AND parse_status LIKE '%requires_review' ''',
            'both_interaction_endpoints_have_accepted_products': '''SELECT COUNT(*) FROM registry_interactions d WHERE
              NOT EXISTS (SELECT 1 FROM product_ingredients c WHERE c.accepted=1 AND c.ddinter_id=d.drug_a_id)
              OR NOT EXISTS (SELECT 1 FROM product_ingredients c WHERE c.accepted=1 AND c.ddinter_id=d.drug_b_id)''',
            'unique_local_interaction_pairs': '''SELECT COUNT(*) FROM (SELECT pair_id FROM registry_interactions GROUP BY pair_id HAVING COUNT(*)<>1)''',
            'evidence_references_existing_studies_and_interactions': '''SELECT COUNT(*) FROM study_pair_evidence e
              LEFT JOIN studies s USING(nct_id) LEFT JOIN registry_interactions d USING(pair_id)
              WHERE s.nct_id IS NULL OR d.pair_id IS NULL OR s.has_posted_results<>1''',
            'no_unreviewed_study_becomes_confirmed_support': '''SELECT COUNT(*) FROM study_pair_evidence
              WHERE review_status<>'pending' OR supports_interaction<>'not_assessed' OR supports_source_severity<>'not_assessed'
              OR pk_outcome_indices_are_pair_specific<>0 OR link_type<>'CANDIDATE_EVIDENCE_FOR' ''',
            'search_only_studies_do_not_create_pair_evidence': '''SELECT COUNT(*) FROM study_pair_evidence WHERE screening_tier='search_only_requires_relevance_review' ''',
        }
        for name, query in queries.items():
            checks[name] = db.execute(query).fetchone()[0] == 0
        checks['sqlite_integrity'] = db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        mentions = defaultdict(list)
        for row in db.execute('SELECT * FROM study_drug_mentions'):
            mentions[row['nct_id']].append(dict(row))
        evidence = defaultdict(list)
        for row in db.execute('SELECT * FROM study_pair_evidence'):
            evidence[row['nct_id']].append(dict(row))
        text_count = 0
        study_refs_valid = True
        for study_row in db.execute('SELECT * FROM studies'):
            nct = study_row['nct_id']
            record = json.loads((ROOT / study_row['record_path']).read_text())
            study_refs_valid &= record['protocolSection']['identificationModule']['nctId'] == nct
            study_refs_valid &= record.get('hasResults') is True and bool(record.get('resultsSection'))
            paths_by_drug = defaultdict(set)
            arms_by_drug = defaultdict(set)
            for mention in mentions[nct]:
                text = pointer(record, mention['field_path'])
                if text[mention['start_char']:mention['end_char']] != mention['matched_text']:
                    raise ValueError(f'Invalid character offsets for {nct}')
                if any(segment in mention['field_path'] for segment in ('eligibilityModule', 'referencesModule', 'adverseEventsModule')):
                    raise ValueError(f'Excluded field used for evidence: {nct}')
                text_count += 1
                if mention['accepted_identity']:
                    paths_by_drug[mention['ddinter_id']].add(mention['field_path'])
                    if mention['field_kind'] == 'intervention':
                        arms_by_drug[mention['ddinter_id']].update(json.loads(mention['arm_labels']))
            for item in evidence[nct]:
                a, b = item['drug_a_id'], item['drug_b_id']
                shared_paths = set(json.loads(item['shared_field_paths']))
                shared_arms = set(json.loads(item['shared_arm_labels']))
                if not shared_paths and not shared_arms:
                    raise ValueError(f'Evidence pair lacks a shared context: {nct}')
                if not shared_paths <= (paths_by_drug[a] & paths_by_drug[b]):
                    raise ValueError(f'Invalid shared field evidence: {nct}')
                if not shared_arms <= (arms_by_drug[a] & arms_by_drug[b]):
                    raise ValueError(f'Invalid shared-arm evidence: {nct}')
                outcomes = record['resultsSection'].get('outcomeMeasuresModule', {}).get('outcomeMeasures', [])
                if any(i < 0 or i >= len(outcomes) for i in json.loads(item['study_level_pk_outcome_indices'])):
                    raise ValueError(f'Invalid result-measure reference: {nct}')
        checks['all_study_ids_and_posted_results_verified'] = bool(study_refs_valid)
        checks['all_drug_mentions_point_to_original_text'] = text_count == summary['drug_mention_occurrences']
        checks['pair_evidence_contexts_and_result_pointers_valid'] = True
        # Every domestic edge must preserve the source pair and severity.
        source_pairs = {}
        import csv
        with (ROOT / 'data/processed/ddi_interactions.csv').open() as handle:
            for row in csv.DictReader(handle):
                source_pairs[row['pair_id']] = row
        source_agreement = True
        for row in db.execute('SELECT * FROM registry_interactions'):
            source = source_pairs.get(row['pair_id'], {})
            source_agreement &= all(row[key] == source.get(key) for key in ('drug_a_id','drug_b_id','severity','source_files'))
        checks['all_interactions_preserve_source_identity_severity_and_provenance'] = bool(source_agreement)
    directory = ROOT / 'data/processed/knowledge_graph'
    manifest = json.loads((directory / 'manifest.json').read_text())
    ids, edges, node_types, edge_types = set(), [], Counter(), Counter()
    for entry in manifest['files']:
        path = directory / entry['file']
        if path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
            raise ValueError(f'Graph part checksum mismatch: {path}')
        with path.open() as handle:
            for line in handle:
                item = json.loads(line)
                if 'id' in item:
                    if item['id'] in ids:
                        raise ValueError(f'Duplicate graph node: {item["id"]}')
                    ids.add(item['id'])
                    node_types[item['type']] += 1
                else:
                    edges.append((item['source'], item['target']))
                    edge_types[item['type']] += 1
    checks['graph_node_ids_unique_and_counts_agree'] = len(ids) == manifest['node_count'] == summary['graph']['node_count']
    checks['graph_edge_counts_agree'] = len(edges) == manifest['edge_count'] == summary['graph']['edge_count']
    checks['all_graph_edge_endpoints_exist'] = all(a in ids and b in ids for a, b in edges)
    checks['no_safe_with_or_confirmed_study_support_edges'] = not any(key in edge_types for key in ('SAFE_WITH','CONFIRMS_INTERACTION','SUPPORTS_INTERACTION'))
    report = {'checks': checks, 'all_passed': all(checks.values()), 'verified_mention_occurrences': text_count,
              'node_types': dict(node_types), 'edge_types': dict(edge_types)}
    (ROOT / 'reports/medication_kg_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    coverage = summary['product_mapping_coverage']
    text = f'''# Medication knowledge graph integration report

## Registry mapping

The build maps {summary['products']:,} registry product rows independently of the SIDER matching results. All parsed components are mapped for {coverage.get('Complete', 0):,} products ({summary['complete_coverage_percent']}%); {coverage.get('Partial', 0):,} products are partially mapped and {coverage.get('Unmapped', 0):,} have no accepted mapping. There are {summary['accepted_component_mappings']:,} accepted component mappings to {summary['ddinter_entities_with_accepted_products']:,} distinct DDInter entities.

“Complete” describes coverage of the parsed ingredient list. It does not establish clinical formulation, dose or patient-specific equivalence. Source names and explicit route qualifiers drive matching; unverified routes, special formulations, salts and unresolved descriptors remain available for review. The reviewed synonym file supplies source URLs. No approximate names or ATC-only identities are accepted.

## DDI records and studies

There are {summary['registry_ingredient_pair_interactions']:,} source-reported DDInter pair records with both endpoints mapped to at least one product. These are ingredient/entity pairs, not a Cartesian expansion into millions of packaging pairs. Known mappings from partially mapped products may contribute records, so use each product's coverage flag when performing a lookup.

The build scanned {summary['studies_processed']:,} full posted-results study records, verifying their source manifest checksums. It preserved {summary['drug_mention_occurrences']:,} drug-name occurrences with original field paths and character offsets. Ambiguous route names were not silently resolved.

There are {summary['candidate_study_pair_links']:,} candidate study/pair links, involving {summary['studies_linked_to_local_interactions']:,} studies and {summary['local_interactions_with_candidate_studies']:,} local interactions. Both drug names must occur in a shared source field or in interventions sharing an arm label, and the study must pass the earlier core-field lexical screen. These criteria establish candidate relevance only: two names can appear in a discussion, comparison, or multi-drug regimen without being the pair whose interaction was tested.

All links are `CANDIDATE_EVIDENCE_FOR`, `review_status=pending`, `supports_interaction=not_assessed`, and `supports_source_severity=not_assessed`. Pharmacokinetic result-measure indexes are study-level review pointers; they are not automatically pair-specific. No confirmed clinical-study support links were created. Review doses, arms, exposure comparisons and numerical results before changing those statuses.

## Graph and validation

The graph contains {summary['graph']['node_count']:,} nodes and {summary['graph']['edge_count']:,} edges in bounded JSONL parts under `data/processed/knowledge_graph/`. Every edge endpoint exists and each node ID is unique. SQLite tables are in `data/intermediate/medication_kg.sqlite`.

Validation: {sum(checks.values())}/{len(checks)} checks passed. Checks cover source-file hashes, mapping coverage, route compatibility, DDInter pair/severity provenance, study identifiers/results, all mention offsets, shared pair contexts, result pointers, graph identities, checksums and references. See `medication_kg_validation.json` for individual results.

## Scope

The graph preserves source-reported DDI severity, including `Unknown`. Missing mappings or absent pair records never mean safe. Mapping completeness and candidate study links do not authorize medication use. Source formulation details and independent clinical review are still required for a patient-facing decision tool.

The existing Drive `wbs-data-v1.zip` predates this graph and the DDI/study acquisitions; create a new versioned snapshot to share the expanded data. Data and reports stay ignored by Git. See `docs/knowledge_graph.md` for file definitions, queries, sources and limitations.
'''
    (ROOT / 'reports/medication_kg_report.md').write_text(text, encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not report['all_passed']:
        raise SystemExit('Medication graph validation failed')


if __name__ == '__main__':
    validate()
