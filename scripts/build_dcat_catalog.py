"""Generate DCAT-AP 3 metadata (JSON-LD) for a challenge release and validate it.

    .venv/bin/python -m scripts.build_dcat_catalog --version v1 \
        [--base-url https://…/v1/] [--publisher "Team …"] [--contact mailto:team@example.org] [--strict]

Writes data/challenge/<version>/public/catalog.jsonld (published with the data) describing three datasets:
the registry snapshot, the public training/test-input data and the non-public test labels. Sizes and SHA-256
checksums come from the release manifest. Values that only the organisers can supply (publisher, contact
point, download location, registry licence) are never invented: they are omitted and reported as open items.
--strict makes open items an error.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EU = 'http://publications.europa.eu/resource/authority/'
IANA = 'https://www.iana.org/assignments/media-types/'
CC_BY_NC_SA = 'https://creativecommons.org/licenses/by-nc-sa/4.0/'
SAFETY = ('none_documented means no interaction record was found in the reference source; it does not mean the '
          'combination is safe. Research use only; not for clinical decisions.')
CONTEXT = {
    'dcat': 'http://www.w3.org/ns/dcat#', 'dct': 'http://purl.org/dc/terms/', 'foaf': 'http://xmlns.com/foaf/0.1/',
    'vcard': 'http://www.w3.org/2006/vcard/ns#', 'adms': 'http://www.w3.org/ns/adms#', 'spdx': 'http://spdx.org/rdf/terms#',
    'xsd': 'http://www.w3.org/2001/XMLSchema#', 'rdfs': 'http://www.w3.org/2000/01/rdf-schema#',
}
FILES = {
    'registry.csv': ('registry', 'Eligible registry products', 'Brand ID, Latin and Cyrillic brand name, ATC code, form and strength.', 'CSV'),
    'brand_to_drug.csv': ('registry', 'Brand to active-ingredient mapping', 'Brand ID to DDInter drug ID with match status and evidence.', 'CSV'),
    'drugs.csv': ('training', 'Drug nodes', 'DDInter drug ID, name, ATC codes and brand count for the 245 drugs.', 'CSV'),
    'train.csv': ('training', 'Training pairs', 'Unordered drug pairs with severity class (none_documented, minor, moderate, major).', 'CSV'),
    'test_input.jsonl': ('training', 'Test inputs (no labels)', 'JSON Lines: pair_id, brand names and brand IDs to predict.', 'JSON'),
    'sample_submission.jsonl': ('training', 'Sample submission', 'JSON Lines: one prediction per test pair in the required format.', 'JSON'),
}


def literal(text, lang='en'):
    return {'@value': text, '@language': lang}


def uri(value):
    return {'@id': value}


def distribution(name, info, base_url, license_uri, rights, package_url=None):
    _, title, description, fmt = FILES.get(name, (None, name, name, 'CSV'))
    if base_url:  # each file individually downloadable
        target = base_url.rstrip('/') + '/' + name
        links = {'dcat:accessURL': uri(target), 'dcat:downloadURL': uri(target)}
    elif package_url:  # file is reached through the published release package
        links = {'dcat:accessURL': uri(package_url)}
        description = f'{description} File {name} inside the release package (ZIP); checksum below is for the file itself.'
    else:
        links = {'dcat:accessURL': uri(name)}
    item = {
        '@type': 'dcat:Distribution', 'dct:title': literal(title), 'dct:description': literal(description), **links,
        'dct:format': uri(EU + 'file-type/' + fmt),
        'dcat:byteSize': {'@value': str(info['bytes']), '@type': 'xsd:nonNegativeInteger'},
        'spdx:checksum': {'@type': 'spdx:Checksum', 'spdx:algorithm': uri('http://spdx.org/rdf/terms#checksumAlgorithm_sha256'),
                          'spdx:checksumValue': {'@value': info['sha256'], '@type': 'xsd:hexBinary'}},
        'dct:rights': {'@type': 'dct:RightsStatement', 'rdfs:label': literal(rights)},
    }
    if fmt == 'CSV':
        item['dcat:mediaType'] = uri(IANA + 'text/csv')
    if license_uri:
        item['dct:license'] = uri(license_uri)
    return item


def build(manifest, base_url=None, publisher=None, contact=None, registry_license=None, landing_page=None, spec_url=None,
          package_url=None):
    issued = manifest['generated_at'][:10]
    files = {Path(path).name: info for path, info in manifest['files'].items() if info['access'] == 'public'}
    hidden = {Path(path).name: info for path, info in manifest['files'].items() if info['access'] == 'hidden'}
    split = manifest['split']
    common = {
        'dct:issued': {'@value': issued, '@type': 'xsd:date'}, 'dct:modified': {'@value': issued, '@type': 'xsd:date'},
        'dcat:theme': uri(EU + 'data-theme/HEAL'), 'dct:spatial': uri(EU + 'country/MKD'),
        'adms:versionInfo': manifest['version'],
    }
    if publisher:
        common['dct:publisher'] = {'@type': 'foaf:Agent', 'foaf:name': literal(publisher)}
    if contact:
        common['dcat:contactPoint'] = {'@type': 'vcard:Kind', 'vcard:fn': publisher or 'Challenge organisers',
                                       'vcard:hasEmail': uri(contact if contact.startswith('mailto:') else 'mailto:' + contact)}
    if landing_page:
        common['dcat:landingPage'] = uri(landing_page)
    conforms = {'dct:conformsTo': uri(spec_url)} if spec_url else {}
    registry_rights = ('Derived from the supplied North Macedonia medicines register snapshot. '
                       + ('' if registry_license else 'Upstream licence not yet confirmed with the publisher; '
                          'redistribution terms pending. '))
    label_rights = ('Labels derived from DDInter 2.0 bulk downloads (CC BY-NC-SA 4.0): attribution required, '
                    'non-commercial use only, share-alike. ' + SAFETY)
    registry = {
        '@id': 'dataset/registry', '@type': 'dcat:Dataset', **common,
        'dct:identifier': f"wbs-severity-{manifest['version']}-registry",
        'dct:title': literal('North Macedonia medicines register: challenge snapshot'),
        'dct:description': literal(f"{manifest['eligibility']['brands']} single-ingredient, systemically administered, "
                                   f"completely mapped registry products of {manifest['eligibility']['drugs']} drugs, with ATC "
                                   'codes and their mapping to DDInter drug identifiers.'),
        'dcat:keyword': [literal('medicines'), literal('ATC'), literal('North Macedonia'), literal('лекови', 'mk')],
        'dct:language': [uri(EU + 'language/MKD'), uri(EU + 'language/ENG')],
        'dct:source': uri('https://lekovi.zdravstvo.gov.mk/drugsregister/overview'),
        'dct:provenance': {'@type': 'dct:ProvenanceStatement', 'rdfs:label': literal(
            'Supplied register snapshot (row-position MKROW identifiers, not online register IDs); ingredients mapped by '
            'complete names and documented synonyms without fuzzy matching or salt stripping.')},
        'dct:accessRights': uri(EU + 'access-right/PUBLIC'),
        'dcat:distribution': [distribution(n, files[n], base_url, registry_license, registry_rights, package_url)
                              for n in ('registry.csv', 'brand_to_drug.csv') if n in files],
    }
    if registry_license:
        registry['dct:license'] = uri(registry_license)
    training = {
        '@id': 'dataset/training', '@type': 'dcat:Dataset', **common,
        'dct:identifier': f"wbs-severity-{manifest['version']}-training",
        'dct:title': literal('Medicine interaction severity: training pairs and test inputs'),
        'dct:description': literal(
            f"{split['train']} labelled training pairs over {manifest['eligibility']['drugs']} drugs (classes "
            f"{', '.join(f'{k} {v}' for k, v in sorted(split['train_by_class'].items()))}) and {split['test']} unlabelled "
            'brand-level test inputs. Task: predict the source-reported severity class of an unseen drug pair. ' + SAFETY),
        'dcat:keyword': [literal('drug-drug interaction'), literal('link prediction'), literal('graph neural network'),
                         literal('severity classification')],
        'dct:language': uri(EU + 'language/ENG'),
        'dct:license': uri(CC_BY_NC_SA),
        'dct:source': uri('https://ddinter2.scbdd.com/download/'),
        'dct:provenance': {'@type': 'dct:ProvenanceStatement', 'rdfs:label': literal(
            'DDInter 2.0 bulk CSVs (eight ATC-group files). Unknown-severity pairs excluded; none_documented sampled 1:1 '
            'from undocumented pairs of listing-complete drugs; stratified transductive 80/20 split with seed '
            f"{manifest['config']['seed']} and leakage audit.")},
        'dct:accessRights': uri(EU + 'access-right/PUBLIC'), **conforms,
        'dcat:distribution': [distribution(n, files[n], base_url, CC_BY_NC_SA, label_rights, package_url)
                              for n in ('drugs.csv', 'train.csv', 'test_input.jsonl', 'sample_submission.jsonl') if n in files],
    }
    test = {
        '@id': 'dataset/test-labels', '@type': 'dcat:Dataset', **common,
        'dct:identifier': f"wbs-severity-{manifest['version']}-test-labels",
        'dct:title': literal('Medicine interaction severity: hidden test labels'),
        'dct:description': literal(f"Severity labels for the {split['test']} test pairs ({split['test_public']} public-"
                                   f"leaderboard, {split['test_private']} private). Held by the organisers for evaluation; "
                                   'not distributed. ' + SAFETY),
        'dcat:keyword': [literal('evaluation'), literal('hidden test set')],
        'dct:language': uri(EU + 'language/ENG'),
        'dct:license': uri(CC_BY_NC_SA),
        'dct:accessRights': uri(EU + 'access-right/NON_PUBLIC'), **conforms,
        'dct:source': uri('https://ddinter2.scbdd.com/download/'),
        'adms:sample': uri('dataset/training'),
    }
    if 'test_labels.csv' in hidden:
        test['spdx:checksum'] = {'@type': 'spdx:Checksum',
                                 'spdx:algorithm': uri('http://spdx.org/rdf/terms#checksumAlgorithm_sha256'),
                                 'spdx:checksumValue': {'@value': hidden['test_labels.csv']['sha256'], '@type': 'xsd:hexBinary'}}
    catalog = {
        '@context': CONTEXT, '@id': 'catalog', '@type': 'dcat:Catalog',
        'dct:title': literal('Interaction-severity challenge (WBS 2026/27) data catalogue'),
        'dct:description': literal('Datasets for predicting the source-reported severity of interactions between medicines '
                                   'registered in North Macedonia. ' + SAFETY),
        'dct:language': [uri(EU + 'language/ENG'), uri(EU + 'language/MKD')],
        'dct:issued': common['dct:issued'], 'dct:modified': common['dct:modified'],
        'dcat:themeTaxonomy': uri(EU + 'data-theme'),
        'dcat:dataset': [registry, training, test],
    }
    if base_url:
        catalog['@context'] = {**CONTEXT, '@base': base_url.rstrip('/') + '/'}
    if publisher:
        catalog['dct:publisher'] = common['dct:publisher']
    if landing_page:
        catalog['foaf:homepage'] = uri(landing_page)
    return catalog


def validate(catalog):
    """Return (errors, open_items) against the DCAT-AP mandatory/recommended properties used here."""
    errors, open_items = [], []
    for key in ('dct:title', 'dct:description', 'dcat:dataset'):
        if key not in catalog:
            errors.append(f'catalog missing {key}')
    if 'dct:publisher' not in catalog:
        open_items.append('catalog/datasets: dct:publisher (organiser name) not set (--publisher)')
    for dataset in catalog.get('dcat:dataset', []):
        name = dataset['@id']
        for key in ('dct:title', 'dct:description'):
            if key not in dataset:
                errors.append(f'{name} missing mandatory {key}')
        if 'dct:conformsTo' not in dataset and dataset['@id'] != 'dataset/registry':
            open_items.append(f'{name}: dct:conformsTo (public URL of the challenge specification) not set (--spec-url)')
        if 'dcat:contactPoint' not in dataset:
            open_items.append(f'{name}: dcat:contactPoint not set (--contact)')
        if 'dct:license' not in dataset:
            open_items.append(f'{name}: dct:license not confirmed (--registry-license once known)')
        public = dataset.get('dct:accessRights', {}).get('@id', '').endswith('/PUBLIC')
        for dist in dataset.get('dcat:distribution', []):
            if 'dcat:accessURL' not in dist:
                errors.append(f'{name}: distribution missing mandatory dcat:accessURL')
            elif public and not dist['dcat:accessURL']['@id'].startswith(('http://', 'https://')):
                open_items.append(f"{name}: {dist['dcat:accessURL']['@id']} has no public download URL yet (--base-url or --package-url)")
        if public and not dataset.get('dcat:distribution'):
            errors.append(f'{name}: public dataset without distributions')
        if not public and dataset.get('dcat:distribution'):
            errors.append(f'{name}: non-public dataset must not list distributions')
    return errors, sorted(set(open_items))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', default='v1')
    parser.add_argument('--root', default=str(ROOT), help='Project root holding data/challenge/<version>')
    parser.add_argument('--base-url', help='Public URL of the folder that will hold the release files')
    parser.add_argument('--package-url', help='Public URL of the release ZIP (used when files are not hosted separately)')
    parser.add_argument('--publisher', help='Organising team name')
    parser.add_argument('--contact', help='Contact e-mail (mailto: optional)')
    parser.add_argument('--registry-license', help='Licence URI of the registry snapshot, once confirmed')
    parser.add_argument('--landing-page', help='Challenge landing page URL')
    parser.add_argument('--spec-url', help='Public URL of the challenge specification')
    parser.add_argument('--strict', action='store_true', help='Fail when open items remain')
    args = parser.parse_args(argv)
    release = Path(args.root) / 'data/challenge' / args.version
    manifest = json.loads((release / 'manifest.json').read_text())
    catalog = build(manifest, args.base_url, args.publisher, args.contact, args.registry_license, args.landing_page,
                    args.spec_url, args.package_url)
    errors, open_items = validate(catalog)
    out = release / 'public/catalog.jsonld'
    out.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'wrote {out}')
    for item in open_items:
        print('OPEN:', item)
    for error in errors:
        print('ERROR:', error, file=sys.stderr)
    if errors or (args.strict and open_items):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
