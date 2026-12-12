"""Read-only query layer for the medication knowledge graph web explorer.

Everything here is a source-level lookup. Absent interaction records, incomplete
mappings and pending study candidates never establish that a combination is safe.
"""
import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from scripts.check_medication_pair import check_pair

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / 'data/intermediate/medication_kg.sqlite'
DEFAULT_GRAPH_DIR = ROOT / 'data/processed/knowledge_graph'
DEFAULT_RISK_DB = ROOT / 'data/intermediate/interaction_risk.sqlite'
DEFAULT_RISK_SUMMARY = ROOT / 'reports/interaction_risk_summary.json'
MODEL_SIGNAL_NOTE = ('Model estimate from single-drug label side-effect profiles (OnSIDES), trained on downloaded '
                     'DDInter records. Not a documented interaction, not a probability of harm; a low or missing '
                     'signal never means a combination is safe.')
STUDY_RECORD_ROOT = ROOT / 'data/raw/clinicaltrials'

SEVERITY_ORDER = {'Major': 0, 'Moderate': 1, 'Minor': 2, 'Unknown': 3}

SOURCE_LINKS = {
    'registry': {'label': 'North Macedonia medicines registry (online overview)',
                 'url': 'https://lekovi.zdravstvo.gov.mk/drugsregister/overview',
                 'note': 'MKROW IDs are row positions in the supplied snapshot, not online registry IDs.'},
    'ddinter': {'label': 'DDInter 2.0 bulk downloads',
                'url': 'https://ddinter2.scbdd.com/download/',
                'note': 'Bulk CSVs contain pair severity only: no mechanism, management advice or per-record citation.'},
    'ddinter_terms': {'label': 'DDInter terms (CC BY-NC-SA 4.0)', 'url': 'https://ddinter2.scbdd.com/terms/'},
    'clinicaltrials': {'label': 'ClinicalTrials.gov', 'url': 'https://clinicaltrials.gov/',
                       'note': 'Local snapshot of studies with posted results; search-defined, not exhaustive.'},
}

INTERPRETATION = ('Source-level lookup only. Severity is as reported by the downloaded DDInter files. '
                  'Linked studies are candidates pending review and do not confirm or refute an interaction. '
                  'Missing mappings or missing interaction records do not establish safety.')

PAIR_STATUS_TEXT = {
    'source_reported': 'Source-reported interaction record(s) found in downloaded DDInter files.',
    'no_record_in_downloaded_sources': ('No record found in the downloaded sources for the mapped ingredients. '
                                        'This is not evidence of safety: the downloads do not cover the whole database.'),
    'no_record_coverage_incomplete': ('No record found for the ingredients that could be mapped, but at least one '
                                      'ingredient is unmapped, so the pair was only partially checked.'),
    'not_assessable': ('Not assessable: at least one product has no accepted ingredient mapping, so no interaction '
                       'lookup was possible.'),
}


def severity_rank(value):
    return SEVERITY_ORDER.get(value, 4)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def node_label(node):
    kind = node.get('type')
    if kind == 'PharmaceuticalProduct':
        return node.get('latin_name') or node.get('cyrillic_name') or node.get('product_id')
    if kind == 'DDInterDrug':
        return node.get('drug_name') or node.get('drug_id')
    if kind == 'DrugInteraction':
        return f"{node.get('drug_a_name')} ↔ {node.get('drug_b_name')}"
    if kind == 'ClinicalStudy':
        return node.get('nct_id')
    return node.get('label') or node.get('id')


SLIM_KEYS = ('severity', 'mapping_coverage', 'route_context', 'evidence_status', 'review_status',
             'study_candidate_count', 'source_route', 'product_id', 'drug_id', 'nct_id', 'pair_id',
             'strength', 'pharmacy_form', 'study_title', 'screening_tier')


def slim(node):
    out = {'id': node['id'], 'type': node['type'], 'label': node_label(node)}
    out.update({key: node[key] for key in SLIM_KEYS if key in node})
    return out


class GraphIndex:
    """In-memory adjacency over the JSONL graph exports, verified against the manifest."""

    def __init__(self, directory=DEFAULT_GRAPH_DIR, verify=True):
        directory = Path(directory)
        manifest = json.loads((directory / 'manifest.json').read_text())
        self.nodes, self.edges = {}, []
        self.adjacency = defaultdict(list)
        for entry in manifest['files']:
            path = directory / entry['file']
            if verify and sha256(path) != entry['sha256']:
                raise ValueError(f'Checksum mismatch for {path}; rebuild or re-import the graph export.')
            with open(path, encoding='utf-8') as handle:
                for line in handle:
                    record = json.loads(line)
                    if 'source' in record and 'target' in record:
                        index = len(self.edges)
                        record['id'] = f'e{index}'
                        self.edges.append(record)
                        self.adjacency[record['source']].append(index)
                        self.adjacency[record['target']].append(index)
                    else:
                        self.nodes[record['id']] = record
        if len(self.nodes) != manifest['node_count'] or len(self.edges) != manifest['edge_count']:
            raise ValueError('Graph export counts do not match the manifest.')
        self.manifest = manifest

    def node(self, node_id):
        return self.nodes.get(node_id)

    def degree_by_type(self, node_id):
        counts = defaultdict(int)
        for index in self.adjacency.get(node_id, ()):
            counts[self.edges[index]['type']] += 1
        return dict(counts)

    def _sort_key(self, other_id):
        node = self.nodes.get(other_id, {})
        if node.get('type') == 'DrugInteraction':
            return (0, severity_rank(node.get('severity')), -int(node.get('study_candidate_count') or 0),
                    node_label(node))
        return (1, 0, 0, str(node_label(node)).casefold())

    def neighborhood(self, node_id, edge_types=None, node_types=None, severities=None,
                     limit_per_type=40, include_sources=False):
        """Return the one-hop neighbourhood, capped per relation type with truncation counts."""
        if node_id not in self.nodes:
            raise KeyError(node_id)
        grouped = defaultdict(list)
        for index in self.adjacency.get(node_id, ()):
            edge = self.edges[index]
            if edge['type'] == 'FROM_SOURCE' and not include_sources:
                continue
            if edge_types and edge['type'] not in edge_types:
                continue
            other = edge['target'] if edge['source'] == node_id else edge['source']
            other_node = self.nodes.get(other)
            if other_node is None:
                continue
            if node_types and other_node['type'] not in node_types:
                continue
            if severities and other_node['type'] == 'DrugInteraction' and other_node.get('severity') not in severities:
                continue
            grouped[edge['type']].append((other, edge))
        nodes, edges, truncated = {node_id: slim(self.nodes[node_id])}, [], {}
        for relation, items in grouped.items():
            items.sort(key=lambda item: self._sort_key(item[0]))
            shown = items[:limit_per_type]
            truncated[relation] = {'shown': len(shown), 'total': len(items)}
            for other, edge in shown:
                nodes[other] = slim(self.nodes[other])
                edges.append(edge)
        return {'center': node_id, 'nodes': list(nodes.values()), 'edges': edges, 'relations': truncated,
                'degree': self.degree_by_type(node_id)}

    def induced(self, node_ids):
        node_ids = [node_id for node_id in dict.fromkeys(node_ids) if node_id in self.nodes]
        wanted = set(node_ids)
        edge_indices = set()
        for node_id in node_ids:
            for index in self.adjacency.get(node_id, ()):
                edge = self.edges[index]
                if edge['source'] in wanted and edge['target'] in wanted:
                    edge_indices.add(index)
        return {'nodes': [slim(self.nodes[node_id]) for node_id in node_ids],
                'edges': [self.edges[index] for index in sorted(edge_indices)]}


def _casefold(value):
    return '' if value is None else str(value).casefold()


class MedicationStore:
    """Read-only SQLite access. Each call opens its own connection (thread-safe)."""

    def __init__(self, db_path=DEFAULT_DB, graph=None, record_root=STUDY_RECORD_ROOT,
                 risk_db_path=DEFAULT_RISK_DB, risk_summary_path=DEFAULT_RISK_SUMMARY):
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f'{self.db_path} not found; run `make graph` or import the data bundle.')
        self.graph = graph
        self.record_root = Path(record_root).resolve()
        # Optional model-signal layer (`make risk`). The explorer works without it.
        self.risk_db_path = Path(risk_db_path) if risk_db_path and Path(risk_db_path).exists() else None
        self.risk_summary = _risk_summary(risk_summary_path) if self.risk_db_path else None

    @contextmanager
    def connect_risk(self):
        db = sqlite3.connect(self.risk_db_path.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            db.row_factory = sqlite3.Row
            yield db
        finally:
            db.close()

    def model_signals(self, first_ids, second_ids):
        """Model-estimated signals for every mapped ingredient pair; kept apart from source records."""
        if self.risk_db_path is None:
            return {'available': False, 'signals': [], 'pairs_without_profiles': [],
                    'note': 'Model signals are not built; run `make onsides` and `make risk`.'}
        signals, missing = [], []
        with self.connect_risk() as db:
            for a in sorted(first_ids):
                for b in sorted(second_ids):
                    if a == b:
                        continue
                    low, high = sorted((a, b))
                    row = db.execute('SELECT * FROM registry_pair_signals WHERE drug_a_id=? AND drug_b_id=?',
                                     (low, high)).fetchone()
                    if row is None:
                        missing.append(f'{low}|{high}')
                    else:
                        signals.append(_signal_record(row))
        signals.sort(key=lambda s: -s['interaction_signal'])
        return {'available': True, 'signals': signals, 'pairs_without_profiles': sorted(set(missing)),
                'note': MODEL_SIGNAL_NOTE}

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db_path.resolve().as_uri() + '?mode=ro', uri=True)
        try:
            db.row_factory = sqlite3.Row
            db.create_function('cf', 1, _casefold, deterministic=True)
            yield db
        finally:
            db.close()

    # ----- search and products -------------------------------------------------
    def search(self, query, limit=20):
        term = _casefold(query).strip()
        if len(term) < 2:
            return {'query': query, 'total_matches': 0, 'products': []}
        with self.connect() as db:
            rows = db.execute('''
                SELECT product_id, latin_name, cyrillic_name, generic_name_multiple, strength, pharmacy_form,
                       code, route_context, mapping_coverage, component_count, mapped_component_count,
                       CASE WHEN cf(latin_name) LIKE :prefix OR cf(cyrillic_name) LIKE :prefix THEN 0
                            WHEN cf(generic_name_multiple) LIKE :prefix THEN 1
                            WHEN instr(cf(latin_name), :term) OR instr(cf(cyrillic_name), :term) THEN 2
                            ELSE 3 END AS rank
                FROM products
                WHERE instr(cf(latin_name), :term) OR instr(cf(cyrillic_name), :term)
                   OR instr(cf(generic_name_multiple), :term) OR instr(cf(code), :term)
                   OR instr(cf(product_id), :term) OR instr(cf(ean_code), :term)
                ORDER BY rank, latin_name, strength, product_id''',
                              {'term': term, 'prefix': term.replace('%', '').replace('_', '') + '%'}).fetchall()
        products = [{k: row[k] for k in row.keys() if k != 'rank'} for row in rows[:limit]]
        return {'query': query, 'total_matches': len(rows), 'products': products}

    def _components(self, db, product_id):
        components = [dict(row) for row in db.execute(
            'SELECT * FROM product_ingredients WHERE product_id=? ORDER BY component_index', (product_id,))]
        names = {}
        candidates = defaultdict(list)
        for row in db.execute('SELECT * FROM mapping_candidates WHERE product_id=? ORDER BY component_index, ddinter_name',
                              (product_id,)):
            candidates[row['component_index']].append(dict(row))
        for component in components:
            drug_id = component['ddinter_id']
            if drug_id and drug_id not in names:
                found = db.execute('SELECT drug_name FROM drugs WHERE drug_id=?', (drug_id,)).fetchone()
                names[drug_id] = found['drug_name'] if found else None
            component['ddinter_name'] = names.get(drug_id) if drug_id else None
            component['candidates'] = candidates.get(component['component_index'], [])
        return components

    @staticmethod
    def coverage_gaps(product, components):
        gaps = []
        for component in components:
            if component['accepted']:
                continue
            gaps.append({'component_index': component['component_index'],
                         'ingredient': component['ingredient_label'],
                         'parse_status': component['parse_status'],
                         'match_status': component['match_status'],
                         'reason': component['match_evidence'],
                         'candidate_ids': component['candidate_ids']})
        notes = []
        if product['route_context'] in ('unknown', 'route_conflict_requires_review', 'multiple_local_routes'):
            notes.append(f"Route context is '{product['route_context']}'; route-specific mappings need review.")
        if not components:
            notes.append('No ingredient components were parsed for this product.')
        return gaps, notes

    def product(self, product_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM products WHERE product_id=?', (product_id,)).fetchone()
            if row is None:
                return None
            product = dict(row)
            components = self._components(db, product_id)
        gaps, notes = self.coverage_gaps(product, components)
        return {'product': product, 'components': components, 'coverage_gaps': gaps, 'coverage_notes': notes,
                'graph_id': 'product:' + product_id,
                'source_links': [SOURCE_LINKS['registry']]}

    # ----- interaction check ---------------------------------------------------
    def _pair(self, db, first, second, info):
        result = check_pair(db, first, second)
        records = sorted(result['source_reported_interactions'],
                         key=lambda r: (severity_rank(r['severity']), r['drug_a_name'], r['drug_b_name']))
        accepted = {pid: any(c['accepted'] for c in info[pid]['components']) for pid in (first, second)}
        complete = {pid: info[pid]['product']['mapping_coverage'] == 'Complete' for pid in (first, second)}
        if records:
            status = 'source_reported'
        elif not all(accepted.values()):
            status = 'not_assessable'
        elif all(complete.values()):
            status = 'no_record_in_downloaded_sources'
        else:
            status = 'no_record_coverage_incomplete'
        return {'product_a_id': first, 'product_b_id': second,
                'status': status, 'status_text': PAIR_STATUS_TEXT[status],
                'coverage_complete_for_both': all(complete.values()),
                'highest_source_severity': records[0]['severity'] if records else None,
                'source_reported_interactions': records,
                'pending_study_candidate_count': sum(len(r['candidate_studies']) for r in records),
                'shared_ddinter_identity_candidates': result['shared_ddinter_identity_candidates'],
                'model_signals': self.model_signals(
                    {c['ddinter_id'] for c in info[first]['components'] if c['accepted']},
                    {c['ddinter_id'] for c in info[second]['components'] if c['accepted']})}

    def check(self, proposed, current, include_current_pairs=True):
        current = [pid for pid in dict.fromkeys(current) if pid and pid != proposed]
        if not proposed:
            raise ValueError('Select a proposed medication.')
        if not current:
            raise ValueError('Select at least one current medication.')
        if len(current) > 25:
            raise ValueError('At most 25 current medications can be checked at once.')
        info = {}
        for pid in [proposed, *current]:
            found = self.product(pid)
            if found is None:
                raise ValueError(f'Unknown product ID: {pid}')
            info[pid] = found
        with self.connect() as db:
            proposed_pairs = [self._pair(db, proposed, pid, info) for pid in current]
            current_pairs = []
            if include_current_pairs:
                for i, first in enumerate(current):
                    for second in current[i + 1:]:
                        pair = self._pair(db, first, second, info)
                        if pair['status'] == 'source_reported' or pair['shared_ddinter_identity_candidates']:
                            current_pairs.append(pair)
        counts = defaultdict(int)
        for pair in proposed_pairs:
            for record in pair['source_reported_interactions']:
                counts[record['severity']] += 1
        statuses = defaultdict(int)
        for pair in proposed_pairs:
            statuses[pair['status']] += 1
        summary = {
            'proposed_pairs_checked': len(proposed_pairs),
            'source_reported_records_by_severity': dict(sorted(counts.items(), key=lambda kv: severity_rank(kv[0]))),
            'pair_status_counts': dict(statuses),
            'products_with_coverage_gaps': [pid for pid, item in info.items()
                                            if item['product']['mapping_coverage'] != 'Complete'],
            'pending_study_candidates': sum(pair['pending_study_candidate_count'] for pair in proposed_pairs),
            'highest_source_severity': min((p['highest_source_severity'] for p in proposed_pairs
                                            if p['highest_source_severity']), key=severity_rank, default=None),
            'model_signals_available': self.risk_db_path is not None,
            'undocumented_model_signals': sum(1 for pair in proposed_pairs for s in pair['model_signals']['signals']
                                              if not s['documented_in_download']),
        }
        return {'proposed': proposed, 'current': current, 'products': info,
                'proposed_pairs': proposed_pairs, 'current_pairs': current_pairs, 'summary': summary,
                'graph': self.check_graph(info, proposed_pairs + current_pairs), 'model': self.risk_summary,
                'interpretation': INTERPRETATION, 'source_links': list(SOURCE_LINKS.values())}

    def check_graph(self, info, pairs):
        if self.graph is None:
            return None
        node_ids = []
        for pid, item in info.items():
            node_ids.append('product:' + pid)
            for component in item['components']:
                node_ids.append(component['ingredient_id'])
                if component['accepted'] and component['ddinter_id']:
                    node_ids.append('drug:' + component['ddinter_id'])
        for pair in pairs:
            for record in pair['source_reported_interactions']:
                node_ids.append(record['interaction_id'])
                node_ids.extend('study:' + study['nct_id'] for study in record['candidate_studies'])
        return self.graph.induced(node_ids)

    # ----- details -------------------------------------------------------------
    def drug(self, drug_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM drugs WHERE drug_id=?', (drug_id,)).fetchone()
            if row is None:
                return None
            products = [dict(r) for r in db.execute('''
                SELECT DISTINCT p.product_id, p.latin_name, p.strength, p.pharmacy_form, p.mapping_coverage,
                       i.ingredient_label, i.match_status, i.match_evidence, i.product_route, i.source_route
                FROM product_ingredients i JOIN products p USING(product_id)
                WHERE i.ddinter_id=? AND i.accepted=1 ORDER BY p.latin_name, p.product_id''', (drug_id,))]
            severity = {r['severity']: r['n'] for r in db.execute('''
                SELECT severity, count(*) n FROM registry_interactions WHERE drug_a_id=? OR drug_b_id=?
                GROUP BY severity''', (drug_id, drug_id))}
            mentions = db.execute('SELECT count(DISTINCT nct_id) FROM study_drug_mentions WHERE ddinter_id=? AND accepted_identity=1',
                                  (drug_id,)).fetchone()[0]
        return {'drug': dict(row), 'graph_id': 'drug:' + drug_id, 'mapped_products': products[:200],
                'mapped_product_count': len(products),
                'local_interactions_by_severity': dict(sorted(severity.items(), key=lambda kv: severity_rank(kv[0]))),
                'studies_mentioning': mentions,
                'source_links': [SOURCE_LINKS['ddinter'], SOURCE_LINKS['ddinter_terms']],
                'note': 'Local interaction counts only include pairs whose two endpoints map to registry products.'}

    def interaction(self, key):
        with self.connect() as db:
            row = db.execute('SELECT * FROM registry_interactions WHERE pair_id=? OR interaction_id=?',
                             (key, key)).fetchone()
            if row is None:
                return None
            record = dict(row)
            evidence = [dict(r) for r in db.execute(
                'SELECT * FROM study_pair_evidence WHERE pair_id=? ORDER BY nct_id', (record['pair_id'],))]
            titles = {r['nct_id']: r['study_title'] for r in db.execute(
                f"SELECT nct_id, study_title FROM studies WHERE nct_id IN ({','.join('?' * len(evidence))})",
                [e['nct_id'] for e in evidence])} if evidence else {}
        for item in evidence:
            item['study_title'] = titles.get(item['nct_id'])
            for key_name in ('shared_field_paths', 'shared_arm_labels', 'study_level_pk_outcome_indices'):
                item[key_name] = _json_list(item[key_name])
        signal = self.model_signals({record['drug_a_id']}, {record['drug_b_id']})
        return {'interaction': record, 'graph_id': record['interaction_id'], 'candidate_studies': evidence,
                'model_signal': {**signal, 'signal': signal['signals'][0] if signal['signals'] else None},
                'model': self.risk_summary,
                'source_links': [SOURCE_LINKS['ddinter'], SOURCE_LINKS['ddinter_terms']],
                'interpretation': ('Severity is the DDInter source label. Candidate studies are pending review; '
                                   'they neither confirm nor contradict this interaction or its severity.')}

    def study(self, nct_id):
        with self.connect() as db:
            row = db.execute('SELECT * FROM studies WHERE nct_id=?', (nct_id,)).fetchone()
            if row is None:
                return None
            study = dict(row)
            mentions = [dict(r) for r in db.execute('''
                SELECT m.field_path, m.field_kind, m.start_char, m.end_char, m.matched_text, m.ddinter_id,
                       m.candidate_ids, m.identity_resolution, m.accepted_identity, m.arm_labels,
                       m.context_excerpt, d.drug_name
                FROM study_drug_mentions m LEFT JOIN drugs d ON d.drug_id=m.ddinter_id
                WHERE m.nct_id=? ORDER BY m.field_path, m.start_char''', (nct_id,))]
            evidence = [dict(r) for r in db.execute(
                'SELECT * FROM study_pair_evidence WHERE nct_id=? ORDER BY pair_id', (nct_id,))]
        for item in mentions:
            item['arm_labels'] = _json_list(item['arm_labels'])
        for item in evidence:
            for key_name in ('shared_field_paths', 'shared_arm_labels', 'study_level_pk_outcome_indices'):
                item[key_name] = _json_list(item[key_name])
        return {'study': study, 'graph_id': 'study:' + nct_id, 'record': self.study_record(study['record_path']),
                'mentions': mentions[:300], 'mention_count': len(mentions), 'candidate_pair_links': evidence,
                'source_links': [{'label': f'{nct_id} on ClinicalTrials.gov', 'url': study['study_url']},
                                 SOURCE_LINKS['clinicaltrials']],
                'interpretation': ('Drug mentions are lexical matches in study text, not confirmed administration. '
                                   'All pair links are pending review.')}

    def study_record(self, record_path):
        """Extract a compact, read-only summary from the cached full study JSON."""
        if not record_path:
            return None
        path = (ROOT / record_path).resolve()
        if self.record_root not in path.parents or not path.is_file():
            return None
        data = json.loads(path.read_text(encoding='utf-8'))
        protocol = data.get('protocolSection', {})
        ident = protocol.get('identificationModule', {})
        arms = protocol.get('armsInterventionsModule', {})
        outcomes = (data.get('resultsSection', {}).get('outcomeMeasuresModule', {}) or {}).get('outcomeMeasures', [])
        return {
            'brief_title': ident.get('briefTitle'), 'official_title': ident.get('officialTitle'),
            'overall_status': protocol.get('statusModule', {}).get('overallStatus'),
            'phases': protocol.get('designModule', {}).get('phases', []),
            'study_type': protocol.get('designModule', {}).get('studyType'),
            'conditions': protocol.get('conditionsModule', {}).get('conditions', []),
            'brief_summary': _clip(protocol.get('descriptionModule', {}).get('briefSummary'), 1600),
            'interventions': [{'type': i.get('type'), 'name': i.get('name'),
                               'description': _clip(i.get('description'), 400),
                               'arm_group_labels': i.get('armGroupLabels', [])}
                              for i in arms.get('interventions', [])],
            'arm_groups': [{'label': a.get('label'), 'type': a.get('type'),
                            'description': _clip(a.get('description'), 400),
                            'intervention_names': a.get('interventionNames', [])}
                           for a in arms.get('armGroups', [])],
            'has_results': bool(data.get('hasResults')),
            'outcome_measures': [{'index': i, 'type': o.get('type'), 'title': o.get('title')}
                                 for i, o in enumerate(outcomes)],
        }

    def summary(self):
        report = ROOT / 'reports/medication_kg_summary.json'
        data = json.loads(report.read_text()) if report.exists() else {}
        with self.connect() as db:
            counts = {table: db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                      for table in ('products', 'drugs', 'registry_interactions', 'studies', 'study_pair_evidence')}
        return {'counts': counts,
                'graph': {'nodes': len(self.graph.nodes), 'edges': len(self.graph.edges)} if self.graph else None,
                'report_available': bool(data), 'interpretation': INTERPRETATION,
                'model': self.risk_summary, 'source_links': list(SOURCE_LINKS.values())}


def _signal_record(row):
    record = dict(row)
    for key in ('documented_in_download', 'drug_a_listing_complete', 'drug_b_listing_complete'):
        record[key] = bool(record.get(key))
    record['shared_risk_categories'] = [c for c in (record.get('shared_risk_categories') or '').split('|') if c]
    features = []
    for item in (record.get('top_signal_features') or '').split('|'):
        if ':' in item:
            name, value = item.rsplit(':', 1)
            features.append({'feature': name, 'contribution': float(value)})
    record['top_signal_features'] = features
    return record


def _risk_summary(path):
    """Compact model metadata (evaluation on unseen drugs) shown next to every signal."""
    path = Path(path)
    if not path.exists():
        return {'available': True, 'note': MODEL_SIGNAL_NOTE}
    data = json.loads(path.read_text())
    evaluation = data.get('evaluation', {})

    def metric(task, name):
        value = evaluation.get(task, {}).get('full', {}).get(name)
        return value.get('mean') if isinstance(value, dict) else None

    return {'available': True, 'generated_at': data.get('generated_at'),
            'source': data.get('sources', {}).get('onsides'),
            'scored_pairs': data.get('registry_scored_pairs', {}).get('pairs'),
            'presence_auroc_unseen_drug': metric('documented_interaction', 'one_new_auroc'),
            'presence_auroc_size_only': evaluation.get('documented_interaction', {}).get('size_only', {})
            .get('one_new_auroc', {}).get('mean'),
            'major_auroc_unseen_drug': metric('major_vs_moderate_minor', 'one_new_auroc'),
            'note': MODEL_SIGNAL_NOTE}


def _json_list(value):
    if value in (None, ''):
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return [value]
    return parsed if isinstance(parsed, list) else [parsed]


def _clip(text, length):
    if not text:
        return text
    return text if len(text) <= length else text[:length].rstrip() + '…'
