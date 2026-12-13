import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_dcat_catalog import build, main, validate

MANIFEST = {
    'version': 'v1', 'generated_at': '2026-12-12T21:00:00+00:00', 'config': {'seed': 1},
    'eligibility': {'brands': 10, 'drugs': 4},
    'split': {'train': 8, 'test': 2, 'test_public': 1, 'test_private': 1,
              'train_by_class': {'major': 2, 'minor': 2, 'moderate': 2, 'none_documented': 2}},
    'files': {
        'public/registry.csv': {'bytes': 10, 'sha256': 'a' * 64, 'access': 'public'},
        'public/brand_to_drug.csv': {'bytes': 11, 'sha256': 'b' * 64, 'access': 'public'},
        'public/drugs.csv': {'bytes': 12, 'sha256': 'c' * 64, 'access': 'public'},
        'public/train.csv': {'bytes': 13, 'sha256': 'd' * 64, 'access': 'public'},
        'public/test_input.jsonl': {'bytes': 14, 'sha256': 'e' * 64, 'access': 'public'},
        'hidden/test_labels.csv': {'bytes': 15, 'sha256': 'f' * 64, 'access': 'hidden'},
    },
}


def datasets(catalog):
    return {d['@id']: d for d in catalog['dcat:dataset']}


class CatalogTests(unittest.TestCase):
    def test_structure_licences_and_access(self):
        catalog = build(MANIFEST)
        found = datasets(catalog)
        self.assertEqual(set(found), {'dataset/registry', 'dataset/training', 'dataset/test-labels'})
        training = found['dataset/training']
        self.assertEqual(training['dct:license']['@id'], 'https://creativecommons.org/licenses/by-nc-sa/4.0/')
        self.assertTrue(training['dct:accessRights']['@id'].endswith('/PUBLIC'))
        self.assertEqual(len(training['dcat:distribution']), 3)
        dist = training['dcat:distribution'][0]
        self.assertEqual(dist['spdx:checksum']['spdx:checksumValue']['@value'], 'c' * 64)
        self.assertEqual(dist['dcat:byteSize']['@value'], '12')
        hidden = found['dataset/test-labels']
        self.assertTrue(hidden['dct:accessRights']['@id'].endswith('/NON_PUBLIC'))
        self.assertNotIn('dcat:distribution', hidden)  # hidden labels are never distributed
        self.assertNotIn('dct:license', found['dataset/registry'])  # not invented while unconfirmed
        self.assertIn('does not mean the combination is safe', training['dct:description']['@value'])

    def test_open_items_are_reported_not_invented(self):
        errors, open_items = validate(build(MANIFEST))
        self.assertEqual(errors, [])
        joined = ' '.join(open_items)
        for fragment in ('dct:publisher', 'dcat:contactPoint', 'no public download URL', 'dct:license', 'dct:conformsTo'):
            self.assertIn(fragment, joined)

    def test_complete_metadata_has_no_open_items(self):
        catalog = build(MANIFEST, base_url='https://data.example.org/wbs/v1/', publisher='Team X',
                        contact='team@example.org', registry_license='https://creativecommons.org/licenses/by/4.0/',
                        spec_url='https://example.org/spec')
        errors, open_items = validate(catalog)
        self.assertEqual((errors, open_items), ([], []))
        training = datasets(catalog)['dataset/training']
        self.assertEqual(training['dcat:distribution'][0]['dcat:downloadURL']['@id'],
                         'https://data.example.org/wbs/v1/drugs.csv')
        self.assertEqual(training['dcat:contactPoint']['vcard:hasEmail']['@id'], 'mailto:team@example.org')

    def test_package_url_satisfies_access_without_per_file_download(self):
        catalog = build(MANIFEST, package_url='https://drive.example.org/pkg.zip')
        errors, open_items = validate(catalog)
        self.assertEqual(errors, [])
        self.assertFalse(any('download URL' in item for item in open_items))
        dist = datasets(catalog)['dataset/training']['dcat:distribution'][0]
        self.assertEqual(dist['dcat:accessURL']['@id'], 'https://drive.example.org/pkg.zip')
        self.assertNotIn('dcat:downloadURL', dist)
        self.assertIn('inside the release package', dist['dct:description']['@value'])

    def test_cli_writes_file_and_strict_fails_on_open_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            release = Path(tmp) / 'data/challenge/v1'
            (release / 'public').mkdir(parents=True)
            (release / 'manifest.json').write_text(json.dumps(MANIFEST))
            main(['--root', tmp])
            self.assertIn('dcat:Catalog', (release / 'public/catalog.jsonld').read_text())
            with self.assertRaises(SystemExit):
                main(['--root', tmp, '--strict'])


if __name__ == '__main__':
    unittest.main()
