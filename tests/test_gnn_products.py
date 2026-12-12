import unittest
from scripts.build_gnn_products import component_identity


class ProductIdentityTests(unittest.TestCase):
    def test_unique_substance_candidate_does_not_require_route_claim(self):
        row = dict(parse_status='explicit_components', accepted='0', candidate_ids='DDInter14', ddinter_id='')
        self.assertEqual(component_identity(row), 'DDInter14')
        row['candidate_ids'] = 'DDInter14|DDInter99'
        self.assertEqual(component_identity(row), '')
        row['candidate_ids'] = ''
        self.assertEqual(component_identity(row), '')

    def test_complex_description_is_not_silently_accepted(self):
        row = dict(parse_status='complex_description_requires_review', accepted='0', candidate_ids='DDInter14', ddinter_id='')
        self.assertEqual(component_identity(row), '')
