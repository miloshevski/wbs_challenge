import contextlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.data_bundle import pack, unpack, split_bundle, import_bundle


class DataBundleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.base = Path(self.directory.name)
        self.source = self.base / 'source'
        (self.source / 'data/raw').mkdir(parents=True)
        (self.source / 'data/raw/example.csv').write_text('name\nлек\n', encoding='utf-8')
        self.bundle = self.base / 'data.zip'
        self.destination = self.base / 'clone'

    def test_roundtrip_and_repeat_import(self):
        with contextlib.redirect_stdout(io.StringIO()):
            pack(self.source, self.bundle)
            unpack(self.destination, self.bundle)
            unpack(self.destination, self.bundle)
        self.assertEqual((self.destination / 'data/raw/example.csv').read_bytes(),
                         (self.source / 'data/raw/example.csv').read_bytes())

    def test_existing_files_are_preserved_on_conflict(self):
        with contextlib.redirect_stdout(io.StringIO()):
            pack(self.source, self.bundle)
        target = self.destination / 'data/raw/example.csv'
        target.parent.mkdir(parents=True)
        target.write_text('local changes')
        with self.assertRaises(FileExistsError):
            unpack(self.destination, self.bundle)
        self.assertEqual(target.read_text(), 'local changes')

    def test_path_traversal_is_rejected(self):
        name = 'data/../../outside.csv'
        with zipfile.ZipFile(self.bundle, 'w') as archive:
            archive.writestr(name, 'malformed')
            archive.writestr('DATA_MANIFEST.json', json.dumps({'format_version': 1, 'files': [
                {'path': name, 'bytes': 9, 'sha256': 'invalid'}]}))
        with self.assertRaises(ValueError):
            unpack(self.destination, self.bundle)
        self.assertFalse((self.base / 'outside.csv').exists())

    def test_multipart_roundtrip_and_missing_part(self):
        with contextlib.redirect_stdout(io.StringIO()):
            pack(self.source, self.bundle)
            manifest = split_bundle(self.bundle, part_bytes=100)
            import_bundle(self.destination, manifest)
        self.assertEqual((self.destination / 'data/raw/example.csv').read_bytes(),
                         (self.source / 'data/raw/example.csv').read_bytes())
        self.bundle.with_name(self.bundle.name + '.part001').unlink()
        with self.assertRaises(FileNotFoundError):
            import_bundle(self.base / 'other_clone', manifest)
        self.assertFalse((self.base / 'other_clone').exists())

    def test_corrupted_part_is_rejected_before_import(self):
        with contextlib.redirect_stdout(io.StringIO()):
            pack(self.source, self.bundle)
            manifest = split_bundle(self.bundle, part_bytes=100)
        part = self.bundle.with_name(self.bundle.name + '.part001')
        part.write_bytes(b'changed bytes')
        with self.assertRaises(ValueError):
            import_bundle(self.destination, manifest)
        self.assertFalse(self.destination.exists())


if __name__ == '__main__':
    unittest.main()
