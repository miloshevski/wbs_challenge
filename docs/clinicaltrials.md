# ClinicalTrials.gov interaction-study evidence

This acquisition downloads **complete public study objects** from the [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api). It uses a broad interaction-related phrase search plus the API filter `AREA[HasResults]true`. Exact search terms, pagination size and sort order are versioned in `config/clinicaltrials_search.json`.

## Run or resume

```bash
.venv/bin/python scripts/download_clinicaltrials.py
```

Requests use retries for transient errors, a delay between network requests, and gzip-compressed page caches. A rerun resumes the active snapshot without re-downloading cached pages. It also rebuilds indexes from the cached source records. To collect an updated snapshot:

```bash
.venv/bin/python scripts/download_clinicaltrials.py --new-snapshot
```

Existing snapshots are preserved. A changed search config requires a new snapshot rather than mixing cached queries. No API key is required. Data and reports remain ignored by Git.

## Files

| Path | Contents |
| --- | --- |
| `data/raw/clinicaltrials/active_snapshot.json` | Active snapshot identifier and search-config checksum |
| `data/raw/clinicaltrials/snapshots/<snapshot>/records/NCT########.json` | One full study object per NCT ID |
| `data/raw/clinicaltrials/snapshots/<snapshot>/pages/` | Cached API pages, exact request URLs, page-token chain and UTC retrieval timestamps |
| `data/raw/clinicaltrials/snapshots/<snapshot>/record_manifest.json` | Each record's source page, URL, path, size, SHA-256 checksum and retrieval time |
| `data/raw/clinicaltrials/snapshots/<snapshot>/search_config.json` | Exact search configuration used for this snapshot |
| `data/processed/clinicaltrials_study_index.csv` | Every search-returned record with results, structured interventions, screening tier and review status |
| `data/processed/clinicaltrials_evidence_candidates.csv` | Studies with an explicit interaction phrase in title, condition, summary, detailed description or protocol outcome text |
| `data/processed/clinicaltrials_relevance_review.csv` | Search matches without an explicit phrase in those core fields; these need relevance review |
| `data/processed/clinicaltrials_evidence_nodes.jsonl` | Candidate `ClinicalStudy` nodes with NCT IDs, source URLs and paths to full evidence |
| `data/previews/clinicaltrials_evidence_preview.csv` | First 100 candidate rows for inspection |
| `reports/clinicaltrials_summary.json` | Measured record counts, screening tiers and coverage limitations |

The search endpoint returns the complete study objects when no `fields` projection is requested. We retain all returned sections, including `protocolSection`, `resultsSection`, `documentSection` and `derivedSection` when available. The individual JSON files are serialized study objects from the full search response, not separate per-study HTTP fetches. Structured results, adverse events, arms, eligibility, detailed descriptions, references and document links remain available **where supplied by the source**. This does not download linked PDFs, individual participant data, or publication full texts.

## Interpretation for the graph

Every downloaded study must have `hasResults=true` and a nonempty `resultsSection`. This establishes that summary results are posted; it does not establish a positive interaction, statistical significance, clinical importance, or suitability for a specific patient.

Lexical screening records where interaction terms were found. Title/condition matches receive higher review priority than summary-only or detailed-description/outcome-only matches. Matching search results may include incidental mentions, non-DDI research, botanical/food interactions or multi-drug studies. Automated relevance screening is incomplete and all candidate evidence has `review_status=pending`.

The exported graph records are **study nodes only**. No `INTERACTS_WITH`, `SAFE_WITH`, severity, drug-pair causality, or treatment recommendation edges are generated. Structured intervention names are indexed as supplied, and are not automatically paired. Probe drugs can appear only in narrative descriptions, so structured interventions alone are insufficient.

Before creating an interaction evidence assertion, review the actual arms, administered substances, doses, routes, population, relevant numerical result measures, confidence intervals, comparisons, and any linked publication. A study may demonstrate no meaningful interaction, inconclusive evidence, or an effect limited to specific conditions. Preserve that distinction and source provenance. Do not label every listed drug pair as interacting or use an unreported pair as a negative example.

The search is a reproducible **search-defined snapshot**, not a systematic-review claim of exhaustive coverage. Registry counts can change during pagination. Duplicate IDs and agreement with the initial total are reported; check the acquisition report before use. Search ranking and terminology can miss relevant studies that do not use the selected phrases. These records are not yet mapped to DDInter identifiers or Macedonian products.

The earlier cranberry example, `NCT00200759`, has no posted results and should not be included in this acquisition. ClinicalTrials.gov's [terms](https://clinicaltrials.gov/about-site/terms-conditions) apply; keep NCT IDs, source links and retrieval dates. No new blanket license is assigned to the registry data or linked third-party documents.

The v2 shared data bundle includes all 2,478 full study records, source manifests and evidence indexes. See the [README sharing instructions](../README.md#sharing-data-with-teammates) for all download links and the multipart import command. The older v1 bundle predates this acquisition.
