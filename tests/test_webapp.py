import hashlib
import json
import sqlite3
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from webapp.kg import GraphIndex, MedicationStore
from webapp.server import App, Handler

PRODUCTS = [
    # product_id, latin, cyrillic, generic, coverage, route
    ('P1', 'IBUFEN', 'ИБУФЕН', 'ibuprofen', 'Complete', 'systemic'),
    ('P2', 'ASPIRIN', 'АСПИРИН', 'acetylsalicylic acid', 'Complete', 'systemic'),
    ('P3', 'PARAMIX', 'ПАРАМИКС', 'paracetamol, mysteryine', 'Partial', 'systemic'),
    ('P4', 'VACCINUM', 'ВАКЦИНА', 'complex vaccine description', 'Unmapped', 'unknown'),
    ('P5', 'CAFFEX', 'КАФЕКС', 'caffeine', 'Complete', 'systemic'),
]
COMPONENTS = [
    ('P1', 1, 'ing:ibu', 'ibuprofen', 'single_ingredient', 'D1', 1, 'Exact match', 'complete_name_and_route'),
    ('P2', 1, 'ing:asa', 'acetylsalicylic acid', 'single_ingredient', 'D2', 1, 'Exact match', 'complete_name_and_route'),
    ('P3', 1, 'ing:para', 'paracetamol', 'explicit_components', 'D3', 1, 'Probable match', 'documented_alias'),
    ('P3', 2, 'ing:myst', 'mysteryine', 'explicit_components', '', 0, 'Unmatched', 'no_identity_candidate'),
    ('P4', 1, 'ing:vacc', 'complex vaccine description', 'complex_description_requires_review', '', 0,
     'Ambiguous match', 'complex_description_requires_review'),
    ('P5', 1, 'ing:caf', 'caffeine', 'single_ingredient', 'D4', 1, 'Exact match', 'complete_name_and_route'),
]
DRUGS = [('D1', 'Ibuprofen'), ('D2', 'Aspirin'), ('D3', 'Acetaminophen'), ('D4', 'Caffeine')]
INTERACTIONS = [('D1|D2', 'interaction:12', 'D1', 'Ibuprofen', 'D2', 'Aspirin', 'Major'),
                ('D1|D3', 'interaction:13', 'D1', 'Ibuprofen', 'D3', 'Acetaminophen', 'Unknown')]


def make_db(path):
    db = sqlite3.connect(path)
    db.executescript('''
        CREATE TABLE products (product_id, latin_name, cyrillic_name, generic_name_multiple, strength, pharmacy_form,
            code, ean_code, route_context, mapping_coverage, component_count, mapped_component_count);
        CREATE TABLE product_ingredients (product_id, component_index, ingredient_id, ingredient_label, parse_status,
            ddinter_id, accepted, match_status, match_evidence, candidate_ids, product_route, source_route);
        CREATE TABLE mapping_candidates (product_id, component_index, ingredient_label, ddinter_id, ddinter_name,
            source_route, product_route, accepted, review_reason);
        CREATE TABLE drugs (drug_id, drug_name, source_route, base_name);
        CREATE TABLE registry_interactions (pair_id, interaction_id, drug_a_id, drug_a_name, drug_b_id, drug_b_name,
            severity, study_candidate_count);
        CREATE TABLE studies (nct_id, study_title, study_url, record_path, screening_tier, has_posted_results,
            review_status);
        CREATE TABLE study_drug_mentions (nct_id, field_path, field_kind, start_char, end_char, matched_text,
            normalized_name, ddinter_id, candidate_ids, identity_resolution, accepted_identity, arm_labels,
            context_excerpt, record_path, review_status);
        CREATE TABLE study_pair_evidence (evidence_id, nct_id, pair_id, interaction_id, drug_a_id, drug_a_name,
            drug_b_id, drug_b_name, link_type, link_basis, shared_field_paths, shared_arm_labels,
            study_level_pk_outcome_indices, pk_outcome_indices_are_pair_specific, result_section_pointer,
            record_path, study_url, screening_tier, review_status, supports_interaction, supports_source_severity);
    ''')
    for pid, latin, cyr, generic, coverage, route in PRODUCTS:
        n = sum(1 for c in COMPONENTS if c[0] == pid)
        mapped = sum(1 for c in COMPONENTS if c[0] == pid and c[6])
        db.execute('INSERT INTO products VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                   (pid, latin, cyr, generic, '1 mg', 'tablet', 'N02', '', route, coverage, n, mapped))
    for c in COMPONENTS:
        db.execute('INSERT INTO product_ingredients VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                   (*c, c[5], 'systemic', 'unspecified' if c[6] else ''))
    db.executemany('INSERT INTO drugs VALUES (?,?,?,?)', [(d, n, 'unspecified', n) for d, n in DRUGS])
    db.executemany('INSERT INTO registry_interactions VALUES (?,?,?,?,?,?,?,1)', INTERACTIONS)
    db.execute("INSERT INTO studies VALUES ('NCT1','Ibuprofen aspirin interaction','https://clinicaltrials.gov/study/NCT1',"
               "'',  'title_or_condition', 1, 'pending')")
    db.execute('''INSERT INTO study_pair_evidence VALUES ('ev1','NCT1','D1|D2','interaction:12','D1','Ibuprofen','D2',
        'Aspirin','CANDIDATE_EVIDENCE_FOR','both_named_in_study_title','["/x"]','[]','[0]',0,'/resultsSection','',
        'https://clinicaltrials.gov/study/NCT1','title_or_condition','pending','not_assessed','not_assessed')''')
    db.commit()
    db.close()


def make_graph(directory):
    nodes = [{'id': 'source:ddinter', 'type': 'DataSource', 'label': 'DDInter'}]
    nodes += [{'id': 'drug:' + d, 'type': 'DDInterDrug', 'drug_id': d, 'drug_name': n} for d, n in DRUGS]
    edges = []
    severities = ['Unknown', 'Minor', 'Major', 'Moderate', 'Unknown']
    for index, severity in enumerate(severities):
        nodes.append({'id': f'interaction:x{index}', 'type': 'DrugInteraction', 'severity': severity,
                      'drug_a_name': 'Ibuprofen', 'drug_b_name': f'X{index}', 'study_candidate_count': 0})
        edges.append({'source': f'interaction:x{index}', 'target': 'drug:D1', 'type': 'INVOLVES_DRUG'})
        edges.append({'source': f'interaction:x{index}', 'target': 'source:ddinter', 'type': 'FROM_SOURCE'})
    files = []
    for name, records in (('nodes_0001.jsonl', nodes), ('edges_0001.jsonl', edges)):
        path = directory / name
        path.write_text(''.join(json.dumps(r) + '\n' for r in records))
        files.append({'file': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    (directory / 'manifest.json').write_text(json.dumps(
        {'node_count': len(nodes), 'edge_count': len(edges), 'files': files}))


class WebappFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        make_db(root / 'kg.sqlite')
        (root / 'graph').mkdir()
        make_graph(root / 'graph')
        self.graph = GraphIndex(root / 'graph')
        self.store = MedicationStore(root / 'kg.sqlite', self.graph, risk_db_path=None)

    def tearDown(self):
        self.tmp.cleanup()


class StoreTests(WebappFixture):
    def test_search_is_case_insensitive_for_cyrillic_and_ingredients(self):
        self.assertEqual([p['product_id'] for p in self.store.search('аспирин')['products']], ['P2'])
        self.assertEqual([p['product_id'] for p in self.store.search('IBUPROFEN')['products']], ['P1'])
        self.assertEqual(self.store.search('x')['total_matches'], 0)

    def test_source_reported_pair_keeps_severity_and_pending_studies(self):
        result = self.store.check('P1', ['P2'])
        pair = result['proposed_pairs'][0]
        self.assertEqual(pair['status'], 'source_reported')
        self.assertEqual(pair['highest_source_severity'], 'Major')
        study = pair['source_reported_interactions'][0]['candidate_studies'][0]
        self.assertEqual((study['review_status'], study['supports_interaction']), ('pending', 'not_assessed'))
        self.assertEqual(result['summary']['pending_study_candidates'], 1)

    def test_order_independent_records(self):
        forward = self.store.check('P1', ['P2'])['proposed_pairs'][0]['source_reported_interactions']
        reverse = self.store.check('P2', ['P1'])['proposed_pairs'][0]['source_reported_interactions']
        self.assertEqual([r['pair_id'] for r in forward], [r['pair_id'] for r in reverse])

    def test_missing_records_and_gaps_are_never_called_safe(self):
        result = self.store.check('P5', ['P2', 'P3', 'P4'])
        statuses = {p['product_b_id']: p['status'] for p in result['proposed_pairs']}
        self.assertEqual(statuses, {'P2': 'no_record_in_downloaded_sources',
                                    'P3': 'no_record_coverage_incomplete', 'P4': 'not_assessable'})
        for pair in result['proposed_pairs']:
            self.assertNotIn('safe', pair['status'])
            self.assertIsNone(pair['highest_source_severity'])
        self.assertIn('not evidence of safety', result['proposed_pairs'][0]['status_text'])
        self.assertEqual(sorted(result['summary']['products_with_coverage_gaps']), ['P3', 'P4'])
        gaps = result['products']['P3']['coverage_gaps']
        self.assertEqual([g['ingredient'] for g in gaps], ['mysteryine'])
        self.assertTrue(result['products']['P4']['coverage_notes'])

    def test_partial_product_known_component_still_reports_interaction(self):
        pair = self.store.check('P1', ['P3'])['proposed_pairs'][0]
        self.assertEqual(pair['status'], 'source_reported')
        self.assertFalse(pair['coverage_complete_for_both'])
        self.assertEqual(pair['highest_source_severity'], 'Unknown')

    def test_current_medication_pairs_and_validation(self):
        result = self.store.check('P5', ['P1', 'P2'])
        self.assertEqual([(p['product_a_id'], p['product_b_id']) for p in result['current_pairs']], [('P1', 'P2')])
        with self.assertRaises(ValueError):
            self.store.check('P1', [])
        with self.assertRaises(ValueError):
            self.store.check('P1', ['NOPE'])

    def test_neighborhood_is_capped_sorted_and_hides_sources(self):
        hood = self.graph.neighborhood('drug:D1', limit_per_type=3)
        self.assertEqual(hood['relations']['INVOLVES_DRUG'], {'shown': 3, 'total': 5})
        severities = [n['severity'] for n in hood['nodes'] if n['type'] == 'DrugInteraction']
        self.assertEqual(severities, ['Major', 'Moderate', 'Minor'])
        self.assertNotIn('FROM_SOURCE', hood['relations'])
        major = self.graph.neighborhood('drug:D1', severities={'Major'})
        self.assertEqual(major['relations']['INVOLVES_DRUG']['total'], 1)
        sources = self.graph.neighborhood('interaction:x0', include_sources=True)
        self.assertIn('FROM_SOURCE', sources['relations'])

    def test_model_signals_are_separate_and_optional(self):
        pair = self.store.check('P5', ['P2'])['proposed_pairs'][0]
        self.assertFalse(pair['model_signals']['available'])
        risk = Path(self.tmp.name) / 'risk.sqlite'
        with sqlite3.connect(risk) as db:
            db.execute('''CREATE TABLE registry_pair_signals (pair_id, drug_a_id, drug_a_name, drug_b_id, drug_b_name,
                documented_in_download, source_severity, drug_a_listing_complete, drug_b_listing_complete,
                interaction_signal, signal_percentile, major_if_interacting, shared_risk_categories, shared_effects,
                jaccard, top_signal_features)''')
            db.execute("INSERT INTO registry_pair_signals VALUES ('D2|D4','D2','Aspirin','D4','Caffeine',0,'',1,0,"
                       "0.91,0.99,0.4,'bleeding|hypotension',3,0.2,'both_bleeding:+0.50|cosine:+0.10')")
        store = MedicationStore(Path(self.tmp.name) / 'kg.sqlite', self.graph, risk_db_path=risk,
                                risk_summary_path=Path(self.tmp.name) / 'missing.json')
        result = store.check('P5', ['P2', 'P1'])
        by_partner = {p['product_b_id']: p for p in result['proposed_pairs']}
        caffeine_aspirin = by_partner['P2']
        # The source status is untouched by the model: still "no record", never "safe".
        self.assertEqual(caffeine_aspirin['status'], 'no_record_in_downloaded_sources')
        self.assertEqual(caffeine_aspirin['source_reported_interactions'], [])
        signal = caffeine_aspirin['model_signals']['signals'][0]
        self.assertFalse(signal['documented_in_download'])
        self.assertEqual(signal['shared_risk_categories'], ['bleeding', 'hypotension'])
        self.assertEqual(signal['top_signal_features'][0], {'feature': 'both_bleeding', 'contribution': 0.5})
        self.assertEqual(by_partner['P1']['model_signals']['pairs_without_profiles'], ['D1|D4'])
        self.assertEqual(result['summary']['undocumented_model_signals'], 1)
        self.assertIn('never means a combination is safe', caffeine_aspirin['model_signals']['note'])

    def test_checksum_mismatch_is_rejected(self):
        path = Path(self.tmp.name) / 'graph' / 'nodes_0001.jsonl'
        path.write_text(path.read_text() + '\n')
        with self.assertRaises(ValueError):
            GraphIndex(path.parent)


class HttpTests(WebappFixture):
    def setUp(self):
        super().setUp()
        handler = type('TestHandler', (Handler,), {'app': App(self.store), 'log_message': lambda *a: None})
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        self.base = f'http://127.0.0.1:{self.server.server_address[1]}'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        super().tearDown()

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(req) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            with error:
                payload = error.read()
            return error.code, json.loads(payload) if payload.startswith(b'{') else payload

    def test_search_check_and_details(self):
        self.assertEqual(self.request('/api/search?q=ibu')[1]['products'][0]['product_id'], 'P1')
        status, result = self.request('/api/check', {'proposed': 'P1', 'current': ['P2', 'P4']})
        self.assertEqual(status, 200)
        self.assertEqual([p['status'] for p in result['proposed_pairs']], ['source_reported', 'not_assessable'])
        self.assertEqual(self.request('/api/check?proposed=P1&current=P2')[0], 200)
        self.assertEqual(self.request('/api/interaction/D1%7CD2')[1]['candidate_studies'][0]['nct_id'], 'NCT1')
        self.assertEqual(self.request('/api/neighborhood/drug:D1?limit=2')[1]['relations']['INVOLVES_DRUG']['shown'], 2)

    def test_errors(self):
        self.assertEqual(self.request('/api/check', {'proposed': 'P1', 'current': 'P2'})[0], 400)
        self.assertEqual(self.request('/api/check', {'proposed': 'P1', 'current': []})[0], 400)
        self.assertEqual(self.request('/api/product/NOPE')[0], 404)
        self.assertEqual(self.request('/api/neighborhood/drug:NOPE')[0], 404)
        self.assertEqual(self.request('/%2e%2e/%2e%2e/etc/passwd')[0], 404)


if __name__ == '__main__':
    unittest.main()
