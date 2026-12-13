import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.package_public_release import package


def make_release(root, tamper=False, leak=False):
    release = root / 'release'
    (release / 'public').mkdir(parents=True)
    (release / 'hidden').mkdir()
    files = {'public/train.csv': b'drug_a_id,drug_b_id,severity\n', 'public/test_input.jsonl': b'{}\n',
             'hidden/test_labels.csv': b'pair_id,severity\np1,major\n'}
    manifest = {'version': 'vT', 'files': {}}
    for path, data in files.items():
        (release / path).write_bytes(data)
        manifest['files'][path] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
                                   'access': 'hidden' if path.startswith('hidden') else 'public'}
    if leak:  # a hidden file wrongly marked public
        manifest['files']['hidden/test_labels.csv']['access'] = 'public'
    if tamper:
        (release / 'public/train.csv').write_bytes(b'changed\n')
    (release / 'public/catalog.jsonld').write_text('{"@type": "dcat:Catalog"}')
    (release / 'manifest.json').write_text(json.dumps(manifest))
    return release


class PackageTests(unittest.TestCase):
    def test_only_public_files_and_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = package(make_release(Path(tmp)), Path(tmp) / 'out.zip')
            names = zipfile.ZipFile(result['output']).namelist()
        self.assertEqual(sorted(n.split('/')[-1] for n in names),
                         ['README.txt', 'SHA256SUMS', 'catalog.jsonld', 'test_input.jsonl', 'train.csv'])
        self.assertFalse(any('test_labels' in n for n in names))

    def test_refuses_hidden_or_changed_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                package(make_release(Path(tmp) / 'a', leak=True), Path(tmp) / 'a.zip')
            with self.assertRaises(ValueError):
                package(make_release(Path(tmp) / 'b', tamper=True), Path(tmp) / 'b.zip')

    def test_archive_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            release = make_release(Path(tmp))
            first = package(release, Path(tmp) / 'one.zip')['sha256']
            second = package(release, Path(tmp) / 'two.zip')['sha256']
        self.assertEqual(first, second)


if __name__ == '__main__':
    unittest.main()
