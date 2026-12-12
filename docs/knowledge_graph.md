# Medication knowledge graph

This graph joins the supplied Macedonian registry, downloaded DDInter pairs and full ClinicalTrials.gov records with posted results. It runs locally in Python/SQLite and exports nodes and edges as JSONL parts for use in another graph system.

## Build

First complete the [DDInter download/preparation](ddi.md) and [ClinicalTrials acquisition](clinicaltrials.md). The registry must be at `data/raw/macedonian/lekovi.csv`.

```bash
make graph
```

This runs both:

```bash
.venv/bin/python scripts/build_medication_graph.py
.venv/bin/python scripts/validate_medication_graph.py
```

It does not need network access. Rerunning replaces the derived graph, tables and reports. Full source files and study snapshots are preserved. `make test` runs the mapping, source-screening, bundle and product-pair regression tests.

## Files to use

| File | Meaning |
| --- | --- |
| `data/processed/ddi_product_mapping.csv` | All 5,836 product records, original registry columns, component coverage, inferred route context and original CSV row |
| `data/processed/ddi_product_ingredients.csv` | Every parsed component, accepted DDInter identity or review reason, matching method, route context and synonym sources |
| `data/processed/ddi_mapping_candidates.csv` | Candidate DDInter names and whether accepted, including route mismatch candidates |
| `data/processed/ddi_product_review_required.csv` | Products with incomplete mappings, including partial and unmapped records |
| `data/processed/ddi_registry_interactions.csv` | DDInter pairs whose two endpoints each have at least one accepted product mapping; preserves source severity/provenance and candidate study count |
| `data/processed/ddi_study_drug_mentions.csv.gz` | All lexical occurrences, including ambiguous ones, with NCT ID, exact field path, zero-based end-exclusive character offsets, matched text, excerpt and full-record path |
| `data/processed/ddi_study_pair_evidence.csv` | Candidate NCT-to-DDI links, common field/arm evidence, source record and result pointers, all pending review |
| `data/processed/knowledge_graph/` | Generic JSONL node/edge parts and a checksum/count manifest; each part contains at most 5,000 objects |
| `data/intermediate/medication_kg.sqlite` | Queryable tables behind the exports |
| `data/previews/ddi_registry_interactions_preview.csv` | First 1,000 local interaction records |
| `data/previews/ddi_study_pair_evidence_preview.csv` | First 100 study/pair evidence candidates |
| `reports/medication_kg_summary.json` | Measured coverage, evidence counts, source hashes and graph manifest |
| `reports/medication_kg_validation.json` | Integrity/semantic validation results |
| `reports/medication_kg_report.md` | Readable findings and limitations |

The local interaction count is an **ingredient/entity-pair count**. A pair may apply to many registry products. The files avoid duplicating every possible packaging pair; the lookup utility joins them when needed.

## Graph model

```mermaid
flowchart LR
    P[PharmaceuticalProduct] -->|CONTAINS_INGREDIENT| I[RegistryIngredient with route context]
    I -->|MAPS_TO_DDINTER_DRUG| D[DDInterDrug]
    X[DrugInteraction] -->|INVOLVES_DRUG| D
    S[ClinicalStudy] -->|MENTIONS_DRUG| D
    S -->|CANDIDATE_EVIDENCE_FOR: pending review| X
    P -->|FROM_SOURCE| R[Registry source]
    X -->|FROM_SOURCE| DS[DDInter source]
    S -->|FROM_SOURCE| CS[ClinicalTrials source]
```

`DrugInteraction` is a separate node, so severity, provenance and evidence belong to the interaction rather than to either drug. The two `INVOLVES_DRUG` relationships identify an unordered pair for lookup; this does not erase mechanistic direction from evidence that may later be added.

Unparsed or complex ingredient fields produce `RegistryIngredientDescription` nodes via `HAS_INGREDIENT_DESCRIPTION`, rather than asserted chemical ingredients. Local `MKROW` product IDs refer to row positions in the exact registry snapshot and match the SIDER pipeline's IDs; they are not online registry IDs. Ingredient IDs include route context. DDInter IDs and NCT IDs stay intact and graph IDs have explicit type prefixes.

All 1,939 downloaded DDInter drug entities and all 2,478 retrieved study nodes remain available as context, while interaction nodes are restricted to pairs with two locally mapped endpoints. A study `MENTIONS_DRUG` edge is lexical evidence with source paths; it does not establish administration, coadministration or causality.

## Product mapping rules

Matching uses complete normalized names and the explicitly sourced synonyms in `config/ingredient_aliases.json`, independently of SIDER. It does not infer synonyms from ATC codes or strip salts/stereochemistry. Ambiguous identities are never silently accepted.

Explicit comma/plus/semicolon/slash ingredient lists are split outside parentheses. Vaccine descriptions, immunoglobulin descriptions, electrolyte/nutrition mixtures and other complex descriptions remain unparsed for review. Each combination ingredient is resolved separately; a product is `Complete` only if all parsed components have accepted mappings, `Partial` if some do, otherwise `Unmapped`. This is parsed-list coverage, not proof that the original registry composition is complete.

The Macedonian pharmaceutical form and, where applicable, ATC hints identify route contexts. DDInter explicitly distinguishes some topical, ophthalmic, nasal and otic forms. Those variants must agree with the product route. For example, RETIMOL eye drops map to `Timolol (ophthalmic)`, rather than unqualified `Timolol`. A plain `timolol` study mention cannot resolve those route variants and remains ambiguous.

An unqualified DDInter name can be accepted for a systemic product as an identity match, but its source route remains `unspecified`. Other unverified routes stay unaccepted. Special formulations such as protein-bound/liposomal variants require review when the registry ingredient does not identify the relevant variant. Strength, release mechanism, formulation, doses and clinical applicability are not established: `formulation_validated=0` throughout.

Known component mappings from partially covered products remain useful for locating reported interactions. A lookup must still show the missing-component coverage and must never convert an absent pair into a safety claim.

## Study evidence rules

Each study JSON is checked against the source manifest before processing. Drug-name matches use token boundaries and the longest recognized name, preserving exact original-text offsets. Names shorter than four normalized characters are not scanned, which avoids many abbreviation false positives but loses some possible mentions. Unrecognized brands, investigator codes and uncurated abbreviations are not expanded automatically. Study `otherNames` arrays are retained in the raw JSON but are not automatically treated as drug-identity aliases.

Scanning is restricted to study titles, brief summaries, detailed descriptions and the names/descriptions of `DRUG`/`BIOLOGICAL` interventions. Eligibility exclusions, citations, adverse event labels and baseline laboratory values do not create study-drug links. Even a correctly matched name in an intervention description or narrative might be background, a comparator, a metabolite, or a treatment exclusion; the exported relation is a mention, not a verified administration assertion.

A candidate pair link requires:

1. Both drug entities have accepted registry product mappings.
2. The exact unordered pair exists in the downloaded DDInter records.
3. The study has posted results and an explicit interaction phrase in a core field under the earlier search screen.
4. Unambiguously matched names for both entities appear in one shared field, or in structured interventions sharing an arm label.

Candidate links record whether the common context is a shared arm, title, intervention field or narrative field. Shared arms do not prove simultaneous dosing: dosing sequence and timing require review. Shared narrative fields can mention alternative drugs or background literature. The same study may generate several pair candidates, none of which automatically establish the pair actually tested.

All links use `CANDIDATE_EVIDENCE_FOR`, with `review_status=pending`, `supports_interaction=not_assessed`, and `supports_source_severity=not_assessed`. Study-level PK outcome indexes point reviewers toward relevant results but are explicitly **not pair-specific**. The source DDInter severity is never reassigned from a study title or a co-mention. There are no `SAFE_WITH` or confirmed study-support edges.

To turn a candidate into reviewed evidence, assess the actual substances, arms, formulations, doses, sequence, outcome comparisons, confidence intervals and clinical interpretation. Record whether results support, contradict, or are inconclusive about the specific claim; do not treat a study with no meaningful interaction as a positive DDI label. A future review table should preserve reviewer decisions separately from regenerated candidates.

## Inspect two products

Find registry row IDs:

```bash
.venv/bin/python scripts/check_medication_pair.py --search ibuprofen
.venv/bin/python scripts/check_medication_pair.py --search aspirin
```

Then inspect a pair, for example these rows in the supplied snapshot:

```bash
.venv/bin/python scripts/check_medication_pair.py MKROW000172 MKROW000517
```

The JSON output contains the product/ingredient mapping coverage, source-reported interaction records and pending study candidates. Searching in either product order gives the same interaction records. Shared ingredient identities are reported separately as possible duplication candidates. A `no_record_found_in_downloaded_sources` result is an unknown-coverage finding, never a recommendation that the medications can be combined.

## Provenance and sharing

Keep the original registry snapshot, DDInter source files, ClinicalTrials JSONs and manifests to audit every link. DDInter's downloaded association data is CC BY-NC-SA 4.0; ClinicalTrials source terms and source-document rights remain separate. The registry CSV's exact upstream license remains unverified, as described in the integration report. No combined blanket dataset license is asserted.

All new data and graph exports are ignored by Git. The v2 shared data bundle includes the DDI mappings, full studies and this graph. See the [README sharing instructions](../README.md#sharing-data-with-teammates) for the manifest and two parts. The multipart importer restores the complete project data layout. The older v1 bundle predates these additions.
