import unittest
import sqlite3

from scripts.build_medication_graph import DrugResolver, MentionFinder, infer_route, split_ingredients
from scripts.check_medication_pair import check_pair


class MedicationGraphRules(unittest.TestCase):
    def setUp(self):
        self.resolver = DrugResolver([
            {'drug_id': 'd1', 'drug_name': 'Timolol'},
            {'drug_id': 'd2', 'drug_name': 'Timolol (ophthalmic)'},
            {'drug_id': 'd3', 'drug_name': 'Acetaminophen'},
            {'drug_id': 'd4', 'drug_name': 'Paclitaxel'},
            {'drug_id': 'd5', 'drug_name': 'Paclitaxel (protein-bound)'},
            {'drug_id': 'd6', 'drug_name': 'Metoprolol'},
        ], [{'registry_ingredient': 'paracetamol', 'sider_ingredient': 'acetaminophen', 'source_url': 'test-source'}])

    def test_route_changes_entity_and_plain_trial_name_is_ambiguous(self):
        eye = self.resolver.resolve_product('timolol', 'ophthalmic', 'single_ingredient')
        systemic = self.resolver.resolve_product('timolol', 'systemic', 'single_ingredient')
        self.assertEqual(eye['ddinter_id'], 'd2')
        self.assertEqual(systemic['ddinter_id'], 'd1')
        self.assertEqual(self.resolver.resolve_mention('timolol')[1], '')
        self.assertEqual(self.resolver.resolve_mention('timolol ophthalmic')[1], 'd2')

    def test_documented_alias_without_salt_stripping(self):
        self.assertEqual(self.resolver.resolve_product('paracetamol', 'systemic', 'single_ingredient')['ddinter_id'], 'd3')
        self.assertFalse(self.resolver.resolve_product('metoprolol tartrate', 'systemic', 'single_ingredient')['accepted'])

    def test_complex_descriptions_and_combinations(self):
        self.assertEqual(split_ingredients('amoxicillin, clavulanic acid')[0], ['amoxicillin', 'clavulanic acid'])
        self.assertEqual(split_ingredients('tiotropium/olodaterol')[0], ['tiotropium', 'olodaterol'])
        self.assertEqual(split_ingredients('immunoglobulins, normal human (i.v.)')[1], 'complex_description_requires_review')
        self.assertEqual(len(split_ingredients('vaccine, inactivated, whole cell')[0]), 1)
        self.assertEqual(split_ingredients('drug (salt, hydrate)')[0], ['drug (salt, hydrate)'])

    def test_special_formulation_and_unverified_route_require_review(self):
        self.assertFalse(self.resolver.resolve_product('paclitaxel', 'systemic', 'single_ingredient')['accepted'])
        self.assertFalse(self.resolver.resolve_product('paracetamol', 'topical', 'single_ingredient')['accepted'])

    def test_longest_name_and_original_character_offsets(self):
        text = 'Trial of timolol (ophthalmic) versus acetaminophen.'
        found = list(MentionFinder(self.resolver).find(text))
        self.assertEqual([row[3] for row in found], ['timolol ophthalmic', 'acetaminophen'])
        for start, end, fragment, name in found:
            self.assertEqual(text[start:end], fragment)
        self.assertEqual(list(MentionFinder(self.resolver).find('metoprololol')), [])

    def test_local_route_detection(self):
        self.assertEqual(infer_route('капки за око, раствор', 'S01ED01'), 'ophthalmic')
        self.assertEqual(infer_route('таблета', 'S01ED01'), 'route_conflict_requires_review')
        self.assertEqual(infer_route('таблета', 'D10BA01'), 'systemic')
        self.assertEqual(infer_route('назален спреј, суспензија', 'R01AD12'), 'nasal')

    def test_oral_powders_and_granules_are_systemic(self):
        for form in ('шумлив прашок', 'прашок', 'шумливи гранули', 'гастрорезистентни гранули со продолжено ослободување',
                     'гранули со продолжено ослободување', 'интестинален гел'):
            self.assertEqual(infer_route(form, 'N02BE51'), 'systemic', form)
        for form in ('раствор за перитонеална дијализа', 'медицински гас, компримиран', 'спреј',
                     'прашок за концентрат за раствор за хемодијализа', 'раствор за интраартикуларна употреба',
                     'интраутерин инсерт'):
            self.assertEqual(infer_route(form, 'B05DB'), 'unknown', form)
        self.assertEqual(infer_route('прашок за кожа', 'D06AX'), 'topical')

    def test_lookup_checks_every_component_pair_in_either_order(self):
        with sqlite3.connect(':memory:') as db:
            db.executescript('''
            CREATE TABLE products(product_id TEXT,mapping_coverage TEXT);
            INSERT INTO products VALUES ('P1','Complete'),('P2','Complete');
            CREATE TABLE product_ingredients(product_id TEXT,ddinter_id TEXT,accepted INTEGER);
            INSERT INTO product_ingredients VALUES ('P1','Z',1),('P2','B',1),('P2','C',1);
            CREATE TABLE registry_interactions(drug_a_id TEXT,drug_b_id TEXT,pair_id TEXT);
            INSERT INTO registry_interactions VALUES ('B','Z','B|Z'),('C','Z','C|Z');
            CREATE TABLE study_pair_evidence(pair_id TEXT,nct_id TEXT,study_url TEXT,link_basis TEXT,
              review_status TEXT,supports_interaction TEXT,supports_source_severity TEXT);
            ''')
            forward = check_pair(db, 'P1', 'P2')
            reverse = check_pair(db, 'P2', 'P1')
        expected = {'B|Z', 'C|Z'}
        self.assertEqual({r['pair_id'] for r in forward['source_reported_interactions']}, expected)
        self.assertEqual({r['pair_id'] for r in reverse['source_reported_interactions']}, expected)


if __name__ == '__main__':
    unittest.main()
