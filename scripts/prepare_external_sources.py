"""Load downloaded external sources into data/intermediate/external_sources.sqlite.

Tables (all keyed to DDInter IDs where an explicit identity exists; unmatched rows are kept):
  fda_enzyme_roles     FDA substrate / inhibitor / inducer table entries (drug, enzyme or transporter, role, strength)
  zenodo_pair_mechanisms, zenodo_pair_enzymes   enzyme-resolved mechanisms for DDInter pairs (CC BY-NC-SA 4.0)
  twosides_pair_signals, twosides_pair_summary  FAERS pair signals for DDInter-mapped drugs (licence not stated)

Identity: DDInter name equality, the accepted OnSIDES/RxNorm mapping from `make risk`, or the cached NLM
RxNav exact-name lookup. No fuzzy matching.
"""
import html
import json
import re
import sqlite3
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/intermediate/external_sources.sqlite'
FOOTNOTE = re.compile(r'\s*\(([a-z](?:\s*,\s*[a-z])*)\)\s*')


def clean(fragment):
    return re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', fragment))).strip()


def split_drugs(cell):
    value = FOOTNOTE.sub(' ', clean(cell))
    items = []
    for part in re.split(r',(?![^()]*\))|;', value):
        part = part.strip(' .')
        if part and part not in ('-', '—'):
            items.append(part)
    return items


def heading_before(page, position):
    heads = list(re.finditer(r'<h[2-4][^>]*>(.*?)</h[2-4]>', page[:position], re.S))
    return clean(heads[-1].group(1)) if heads else ''


def parse_fda(path, source_name):
    page = path.read_text(encoding='utf-8')
    rows = []
    for number, match in enumerate(re.finditer(r'<table.*?</table>', page, re.S)):
        table = match.group(0)
        heading = heading_before(page, match.start())
        caption = clean((re.search(r'<caption[^>]*>(.*?)</caption>', table, re.S) or [None, ''])[1])
        trs = re.findall(r'<tr.*?</tr>', table, re.S)
        if not trs:
            continue
        header = [clean(c) for c in re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', trs[0], re.S)]
        context = 'in_vitro' if 'in vitro' in (heading + caption).lower() else 'clinical'
        for tr in trs[1:]:
            cells = re.findall(r'<t[hd][^>]*>(.*?)</t[hd]>', tr, re.S)
            if len(cells) < 2:
                continue
            target = FOOTNOTE.sub(' ', clean(cells[0])).strip()
            start = 1
            gene = ''
            if header and header[0].lower().startswith('transporter') and len(header) > 2 and header[1].lower() == 'gene':
                gene, start = clean(cells[1]), 2
            for column, cell in enumerate(cells[start:], start):
                label = header[column] if column < len(header) else ''
                lower = label.lower()
                role = ('substrate' if 'substrate' in lower else 'inhibitor' if 'inhibitor' in lower
                        else 'inducer' if 'inducer' in lower else 'marker_reaction' if 'marker' in lower else lower or 'unknown')
                strength = 'strong' if 'strong' in lower else 'moderate' if 'moderate' in lower else \
                    'weak' if 'weak' in lower else 'sensitive' if 'sensitive' in lower else ''
                if role == 'marker_reaction':
                    continue
                for drug in split_drugs(cell):
                    rows.append({'source_page': source_name, 'table_index': number, 'table_heading': heading or caption,
                                 'context': context, 'target': target, 'gene': gene, 'column': label,
                                 'role': role, 'strength': strength, 'drug_name': drug})
    return rows


def ddinter_name_index(kg, risk_db, rxnav_path):
    drugs = pd.read_sql('SELECT drug_id, drug_name, source_route FROM drugs', kg)
    by_name = defaultdict(set)
    for drug_id, name in zip(drugs.drug_id, drugs.drug_name):
        by_name[name.casefold()].add(drug_id)
    by_rxcui = defaultdict(set)
    if risk_db.exists():
        with sqlite3.connect(risk_db) as risk:
            for drug_id, rxcui in risk.execute('SELECT drug_id, rxnorm_id FROM onsides_mapping WHERE accepted=1'):
                by_rxcui[str(rxcui)].add(drug_id)
    rxnav = {}
    if rxnav_path.exists():
        for line in rxnav_path.read_text(encoding='utf-8').splitlines():
            record = json.loads(line)
            rxnav[record['query'].casefold()] = record.get('rxcuis', [])
    unspecified = set(drugs.loc[drugs.source_route == 'unspecified', 'drug_id'])
    onsides_names = {}
    onsides_zip = ROOT / 'data/raw/onsides/onsides-v3.1.1.zip'
    if onsides_zip.exists():
        with zipfile.ZipFile(onsides_zip) as bundle:
            vocab = pd.read_csv(bundle.open('csv/vocab_rxnorm_ingredient.csv'), dtype=str, keep_default_na=False)
        grouped = defaultdict(set)
        for rxcui, name in zip(vocab.rxnorm_id, vocab.rxnorm_name):
            grouped[name.casefold()].add(rxcui)
        onsides_names = {name: sorted(cuis) for name, cuis in grouped.items()}
    return by_name, by_rxcui, rxnav, unspecified, onsides_names


def resolve_name(name, by_name, by_rxcui, rxnav, unspecified, onsides_names=None):
    key = name.casefold()
    direct = by_name.get(key, set())
    if len(direct) == 1:
        return next(iter(direct)), 'ddinter_exact_name'
    cuis = rxnav.get(key, [])
    if len(cuis) == 1:
        hits = {d for d in by_rxcui.get(cuis[0], set()) if d in unspecified}
        if len(hits) == 1:
            return next(iter(hits)), 'rxnav_exact_name_to_onsides_mapping'
    cuis = (onsides_names or {}).get(key, [])
    if len(cuis) == 1:
        # RxNorm ingredient names (US) as distributed in OnSIDES, e.g. FDA "rifampin" -> rifampicin's RxCUI.
        hits = {d for d in by_rxcui.get(cuis[0], set()) if d in unspecified}
        if len(hits) == 1:
            return next(iter(hits)), 'rxnorm_ingredient_name_to_onsides_mapping'
    return '', 'unmatched' if not direct else 'ambiguous'


def build(root=ROOT, sources=('fda', 'zenodo', 'twosides')):
    kg = sqlite3.connect((root / 'data/intermediate/medication_kg.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    index = ddinter_name_index(kg, root / 'data/intermediate/interaction_risk.sqlite', root / 'data/raw/rxnav/rxnav_identity.jsonl')
    out = sqlite3.connect(OUT)
    summary_path = root / 'reports/external_sources_summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    tables = {'fda': ['fda_enzyme_roles'], 'zenodo': ['zenodo_pair_mechanisms', 'zenodo_pair_enzymes'],
              'twosides': ['twosides_pair_signals', 'twosides_conditions', 'twosides_pair_summary']}
    for source in sources:  # rebuild only the selected sources; others stay as loaded
        for table in tables[source]:
            out.execute(f'DROP TABLE IF EXISTS {table}')

    fda_rows = []
    for name in ('table_substrates_inhibitors_inducers.html', 'examples_cyp_transporter_interactions.html'):
        path = root / 'data/raw/fda_ddi_tables' / name
        if 'fda' in sources and path.exists():
            fda_rows += parse_fda(path, name)
    if fda_rows:
        fda = pd.DataFrame(fda_rows)
        resolved = fda.drug_name.map(lambda n: resolve_name(n, *index))
        fda['ddinter_id'] = [r[0] for r in resolved]
        fda['identity_method'] = [r[1] for r in resolved]
        fda.to_sql('fda_enzyme_roles', out, index=False)
        summary['fda_enzyme_roles'] = {'rows': len(fda), 'matched_rows': int((fda.ddinter_id != '').sum()),
                                       'matched_drugs': int(fda.loc[fda.ddinter_id != '', 'ddinter_id'].nunique()),
                                       'by_role': fda.role.value_counts().to_dict()}

    zen = root / 'data/raw/zenodo_enzyme/Zenodo_dataset_v2.4.0.zip'
    if 'zenodo' in sources and zen.exists():
        with zipfile.ZipFile(zen) as bundle:
            prefix = 'ddi-enzyme-severity-resource-2.4.0/data/'
            pairs = pd.read_csv(bundle.open(prefix + 'ddi_enzyme_database.csv'), dtype=str)
            severity = pd.read_csv(bundle.open(prefix + 'ddinter_severity.csv'), dtype=str)
            enzymes = pd.read_csv(bundle.open(prefix + 'enzyme_pair_attribution.csv'), dtype=str)
        pairs = pairs.merge(severity, on=['CID_A', 'CID_B'], how='left')
        expanded = []
        for row in pairs.itertuples():
            for a in re.split(r'[;|,\s]+', row.ddinter_ids_A or ''):
                for b in re.split(r'[;|,\s]+', row.ddinter_ids_B or ''):
                    if a and b and a != b:
                        low, high = sorted((a, b))
                        expanded.append({'pair_id': f'{low}|{high}', 'drug_a_id': low, 'drug_b_id': high, 'cid_a': row.CID_A,
                                         'cid_b': row.CID_B, 'enzymes': row.enzymes, 'mechanism': row.mechanism,
                                         'zenodo_severity': row.severity})
        zp = pd.DataFrame(expanded).drop_duplicates()
        zp.to_sql('zenodo_pair_mechanisms', out, index=False)
        enzymes.to_sql('zenodo_pair_enzymes', out, index=False)
        summary['zenodo'] = {'pairs': int(zp.pair_id.nunique()), 'cid_pairs': len(pairs), 'enzyme_attributions': len(enzymes),
                             'license': 'CC BY-NC-SA 4.0'}

    two = root / 'data/raw/twosides/TWOSIDES.csv.gz'
    if 'twosides' in sources and two.exists() and (root / 'data/intermediate/interaction_risk.sqlite').exists():
        by_rxcui = index[1]
        rx_to_drug = {cui: next(iter(ids)) for cui, ids in by_rxcui.items() if len(ids) == 1}
        total = kept = 0
        conditions = {}
        # Stream: each matched chunk is written immediately; condition names go to a dictionary table.
        for chunk in pd.read_csv(two, dtype=str, chunksize=1_000_000):
            total += len(chunk)
            a = chunk.drug_1_rxnorn_id.map(rx_to_drug)
            b = chunk.drug_2_rxnorm_id.map(rx_to_drug)
            mask = a.notna() & b.notna() & (a != b)
            if mask.any():
                part = chunk.loc[mask, ['condition_meddra_id', 'condition_concept_name', 'A', 'B', 'C', 'D', 'PRR',
                                        'PRR_error', 'mean_reporting_frequency']]
                conditions.update(zip(part.condition_meddra_id, part.condition_concept_name))
                low = pd.concat([a[mask], b[mask]], axis=1).min(axis=1)
                high = pd.concat([a[mask], b[mask]], axis=1).max(axis=1)
                compact = pd.DataFrame({'pair_id': low + '|' + high, 'drug_a_id': low, 'drug_b_id': high,
                                        'condition_meddra_id': pd.to_numeric(part.condition_meddra_id, errors='coerce')})
                for column in ('A', 'B', 'C', 'D', 'PRR', 'PRR_error', 'mean_reporting_frequency'):
                    compact[column] = pd.to_numeric(part[column], errors='coerce')
                compact.to_sql('twosides_pair_signals', out, index=False, if_exists='append')
                kept += len(compact)
            print(f'TWOSIDES rows scanned: {total:,} kept: {kept:,}', flush=True)
        pd.DataFrame({'condition_meddra_id': list(conditions), 'condition_name': list(conditions.values())}
                     ).to_sql('twosides_conditions', out, index=False)
        out.execute('CREATE INDEX twosides_pair ON twosides_pair_signals(pair_id)')
        out.execute('''CREATE TABLE twosides_pair_summary AS
            SELECT pair_id, drug_a_id, drug_b_id, COUNT(DISTINCT condition_meddra_id) AS conditions,
                   MAX(PRR) AS max_prr, AVG(PRR) AS mean_prr, MAX(A) AS max_cases
            FROM twosides_pair_signals GROUP BY pair_id''')
        out.execute('CREATE INDEX twosides_summary_pair ON twosides_pair_summary(pair_id)')
        pairs = out.execute('SELECT COUNT(*) FROM twosides_pair_summary').fetchone()[0]
        summary['twosides'] = {'rows_scanned': total, 'rows_kept': kept, 'pairs': pairs,
                               'license': 'not stated; local research use only'}
    out.commit()
    out.close()
    kg.close()
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sources', nargs='*', choices=['fda', 'zenodo', 'twosides'], default=['fda', 'zenodo', 'twosides'])
    build(sources=tuple(parser.parse_args().sources))
