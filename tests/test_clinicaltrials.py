import unittest

from scripts.download_clinicaltrials import index_record, screen_record


def study(title='A drug-drug interaction study'):
    return {'protocolSection': {'identificationModule': {'nctId': 'NCT00000001', 'briefTitle': title},
                               'armsInterventionsModule': {'interventions': [{'type': 'DRUG', 'name': 'Example'}]}},
            'resultsSection': {'outcomeMeasuresModule': {'outcomeMeasures': [{'title': 'Exposure ratio'}]}},
            'hasResults': True}


class ClinicalTrialsEvidenceTests(unittest.TestCase):
    def test_title_relevance_does_not_imply_confirmed_interaction(self):
        record = index_record(study(), 'data/raw/example.json')
        self.assertEqual(record['screening_tier'], 'title_or_condition')
        self.assertEqual(record['review_status'], 'pending')
        self.assertFalse(record['confirmed_interaction_extracted'])
        self.assertEqual(record['result_outcome_measure_count'], 1)

    def test_eligibility_mention_is_not_primary_evidence(self):
        record = study('Unrelated behavioral intervention')
        record['protocolSection']['eligibilityModule'] = {'eligibilityCriteria': 'Exclude drug interaction risks'}
        self.assertEqual(screen_record(record), ('search_only_requires_relevance_review', []))

    def test_detailed_description_is_retained_as_screening_evidence(self):
        record = study('Effects of cranberry supplementation')
        record['protocolSection']['descriptionModule'] = {'detailedDescription': 'We investigate pharmacokinetic interactions.'}
        tier, paths = screen_record(record)
        self.assertEqual(tier, 'detailed_description_or_outcomes')
        self.assertIn('descriptionModule.detailedDescription', paths)


if __name__ == '__main__':
    unittest.main()
