"""Download complete posted-results study JSONs and create a study evidence index.

The API search endpoint returns full study objects when no fields are selected.
Cached compressed pages checkpoint pagination; individual JSON records are kept
unchanged in meaning. This script never infers a confirmed drug-pair interaction.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = 'https://clinicaltrials.gov/api/v2/studies'
PATTERN = re.compile(r'\b(?:drug[\s–—-]+drug[\s–—-]+interactions?|drug[\s–—-]+interactions?|pharmacokinetic[\s–—-]+interactions?|herb[\s–—-]+drug[\s–—-]+interactions?|drug[\s–—-]+food[\s–—-]+interactions?)\b', re.I)
NCT = re.compile(r'NCT\d{8}')


def write_json(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def screen_record(study):
    protocol = study.get('protocolSection', {})
    identity = protocol.get('identificationModule', {})
    description = protocol.get('descriptionModule', {})
    locations = {}
    for field in ('briefTitle', 'officialTitle'):
        locations[f'identificationModule.{field}'] = identity.get(field, '')
    locations['conditionsModule.conditions'] = ' '.join(protocol.get('conditionsModule', {}).get('conditions', []))
    locations['descriptionModule.briefSummary'] = description.get('briefSummary', '')
    locations['descriptionModule.detailedDescription'] = description.get('detailedDescription', '')
    for kind, outcomes in protocol.get('outcomesModule', {}).items():
        if isinstance(outcomes, list):
            locations[f'outcomesModule.{kind}'] = ' '.join(
                str(value) for row in outcomes if isinstance(row, dict) for value in row.values())
    matches = [key for key, value in locations.items() if PATTERN.search(value)]
    if any(key.startswith(('identificationModule.', 'conditionsModule.')) for key in matches):
        tier = 'title_or_condition'
    elif 'descriptionModule.briefSummary' in matches:
        tier = 'brief_summary'
    elif matches:
        tier = 'detailed_description_or_outcomes'
    else:
        tier = 'search_only_requires_relevance_review'
    return tier, matches


def index_record(study, relative_path):
    protocol, results = study['protocolSection'], study.get('resultsSection', {})
    identity = protocol['identificationModule']
    status = protocol.get('statusModule', {})
    design = protocol.get('designModule', {})
    interventions = protocol.get('armsInterventionsModule', {}).get('interventions', [])
    measures = results.get('outcomeMeasuresModule', {}).get('outcomeMeasures', [])
    tier, matches = screen_record(study)
    return {'nct_id': identity['nctId'], 'study_title': identity.get('briefTitle', ''),
            'study_url': f"https://clinicaltrials.gov/study/{identity['nctId']}",
            'record_path': relative_path, 'study_status': status.get('overallStatus', ''),
            'study_type': design.get('studyType', ''),
            'enrollment': design.get('enrollmentInfo', {}).get('count', ''),
            'has_posted_results': study.get('hasResults') is True,
            'has_results_section': bool(results), 'result_outcome_measure_count': len(measures),
            'has_adverse_events_module': bool(results.get('adverseEventsModule')),
            'last_update_posted': status.get('lastUpdatePostDateStruct', {}).get('date', ''),
            'results_first_posted': status.get('resultsFirstPostDateStruct', {}).get('date', ''),
            'conditions': json.dumps(protocol.get('conditionsModule', {}).get('conditions', []), ensure_ascii=False),
            'structured_interventions': json.dumps(interventions, ensure_ascii=False),
            'screening_tier': tier, 'interaction_mention_paths': '|'.join(matches),
            'evidence_role': 'study_with_posted_results', 'review_status': 'pending',
            'confirmed_interaction_extracted': False}


def download(root=ROOT, new_snapshot=False):
    config = json.loads((root / 'config/clinicaltrials_search.json').read_text())
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    raw = root / 'data/raw/clinicaltrials'
    raw.mkdir(parents=True, exist_ok=True)
    pointer = raw / 'active_snapshot.json'
    if pointer.exists() and not new_snapshot:
        state = json.loads(pointer.read_text())
        if state['config_sha256'] != config_hash:
            raise ValueError('Search config changed. Use --new-snapshot instead of mixing searches.')
    else:
        state = {'snapshot': datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'),
                 'started_at_utc': datetime.now(timezone.utc).isoformat(), 'config_sha256': config_hash}
        write_json(pointer, state)
    snapshot = raw / 'snapshots' / state['snapshot']
    pages, records = snapshot / 'pages', snapshot / 'records'
    for directory in (pages, records, root / 'data/processed', root / 'reports'):
        directory.mkdir(parents=True, exist_ok=True)
    write_json(snapshot / 'search_config.json', config)
    session = requests.Session()
    session.headers['User-Agent'] = 'WBS-academic-DDI-evidence/1.0 (ClinicalTrials.gov API v2)'
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504], respect_retry_after_header=True)))
    index, manifest = {}, {}
    repeated, total_count, page_no, next_token = [], None, 1, None
    while True:
        page_path = pages / f'page_{page_no:05d}.json.gz'
        if page_path.exists():
            with gzip.open(page_path, 'rt', encoding='utf-8') as handle:
                cached = json.load(handle)
            if cached['request_page_token'] != next_token:
                raise ValueError(f'Cached pagination chain mismatch: {page_path}')
            payload, fetched_at, request_url = cached['response'], cached['fetched_at_utc'], cached['request_url']
        else:
            params = {'query.term': config['query'], 'filter.advanced': config['results_filter'],
                      'pageSize': config['page_size'], 'format': 'json', 'sort': config['sort']}
            if page_no == 1:
                params['countTotal'] = 'true'
            if next_token:
                params['pageToken'] = next_token
            response = session.get(ENDPOINT, params=params, timeout=(20, 180))
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload.get('studies'), list):
                raise ValueError('Unexpected ClinicalTrials.gov search response')
            fetched_at = datetime.now(timezone.utc).isoformat()
            request_url = response.url
            cached = {'request_page_token': next_token, 'request_url': request_url,
                      'fetched_at_utc': fetched_at, 'response': payload}
            temporary = page_path.with_suffix('.partial')
            with gzip.open(temporary, 'wt', encoding='utf-8') as handle:
                json.dump(cached, handle, ensure_ascii=False)
            temporary.replace(page_path)
            time.sleep(.6)
        if page_no == 1:
            total_count = payload.get('totalCount')
        for study in payload['studies']:
            nct_id = study.get('protocolSection', {}).get('identificationModule', {}).get('nctId', '')
            if not NCT.fullmatch(nct_id):
                raise ValueError(f'Invalid NCT identifier on page {page_no}')
            if study.get('hasResults') is not True or not study.get('resultsSection'):
                raise ValueError(f'API results-filter mismatch: {nct_id}')
            if nct_id in index:
                repeated.append(nct_id)
                continue
            path = records / f'{nct_id}.json'
            write_json(path, study)
            relative = path.relative_to(root).as_posix()
            index[nct_id] = index_record(study, relative)
            manifest[nct_id] = {'nct_id': nct_id, 'path': relative,
                                'record_api_url': f'{ENDPOINT}/{nct_id}',
                                'collected_from_search_page': page_no, 'fetched_at_utc': fetched_at,
                                'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        print(f'Page {page_no}: {len(payload["studies"])} records; {len(index)} unique of {total_count}', flush=True)
        next_token = payload.get('nextPageToken')
        if not next_token:
            break
        page_no += 1
    rows = sorted(index.values(), key=lambda x: x['nct_id'])
    candidates = [row for row in rows if row['screening_tier'] != 'search_only_requires_relevance_review']
    review = [row for row in rows if row['screening_tier'] == 'search_only_requires_relevance_review']
    (root / 'data/previews').mkdir(exist_ok=True)
    with (root / 'data/previews/clinicaltrials_evidence_preview.csv').open('w', newline='', encoding='utf-8') as handle:
        if candidates:
            writer = csv.DictWriter(handle, fieldnames=list(candidates[0]))
            writer.writeheader()
            writer.writerows(candidates[:100])
    for name, subset in [('clinicaltrials_study_index.csv', rows),
                         ('clinicaltrials_evidence_candidates.csv', candidates),
                         ('clinicaltrials_relevance_review.csv', review)]:
        with (root / 'data/processed' / name).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else list(index_record(
                {'protocolSection': {'identificationModule': {'nctId': 'NCT00000000'}}}, '')))
            writer.writeheader()
            writer.writerows(subset)
    with (root / 'data/processed/clinicaltrials_evidence_nodes.jsonl').open('w', encoding='utf-8') as handle:
        for row in candidates:
            handle.write(json.dumps({'id': row['nct_id'], 'type': 'ClinicalStudy',
                'title': row['study_title'], 'source_url': row['study_url'], 'record_path': row['record_path'],
                'has_posted_results': True, 'screening_tier': row['screening_tier'],
                'review_status': 'pending', 'confirmed_interaction_extracted': False}, ensure_ascii=False) + '\n')
    summary = {'snapshot': state['snapshot'], 'search_started_at_utc': state['started_at_utc'],
               'finished_at_utc': datetime.now(timezone.utc).isoformat(), 'config': config,
               'api_reported_total_at_start': total_count, 'unique_records_downloaded': len(rows),
               'pages': page_no, 'duplicate_nct_ids_across_pages': repeated,
               'count_matches_start_total': len(rows) == total_count,
               'records_with_posted_results_and_results_section': sum(row['has_posted_results'] and row['has_results_section'] for row in rows),
               'screening_tier_counts': dict(Counter(row['screening_tier'] for row in rows)),
               'evidence_candidates': len(candidates), 'search_only_relevance_review': len(review),
               'records_with_result_outcome_measures': sum(row['result_outcome_measure_count'] > 0 for row in rows),
               'records_with_adverse_events_module': sum(row['has_adverse_events_module'] for row in rows),
               'confirmed_interaction_edges_created': 0,
               'raw_records_directory': records.relative_to(root).as_posix(),
               'raw_record_bytes': sum(record['bytes'] for record in manifest.values()),
               'limitations': ['Search-defined snapshot, not exhaustive DDI literature coverage',
                              'Posted results do not imply a positive or clinically important interaction',
                              'Lexical screening is not expert relevance assessment',
                              'Not yet mapped to Macedonian medicines or DDInter',
                              'Search results can change during pagination; inspect count/duplicate checks']}
    write_json(snapshot / 'record_manifest.json', list(manifest.values()))
    write_json(snapshot / 'summary.json', summary)
    write_json(root / 'reports/clinicaltrials_summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--new-snapshot', action='store_true', help='Start a new download instead of resuming cached pages')
    args = parser.parse_args()
    download(args.root.resolve(), args.new_snapshot)
