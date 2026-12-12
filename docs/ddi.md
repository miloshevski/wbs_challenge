# Drug–drug interaction source

DDInter 2.0 is the starting source for the academic medication knowledge graph. Its [official download page](https://ddinter2.scbdd.com/download/) currently publishes eight CSVs, for ATC groups A, B, D, H, L, P, R and V. The pipeline only downloads those published resources and does not invent URLs for missing groups.

## Download and prepare

```bash
.venv/bin/python scripts/download_ddi.py
.venv/bin/python scripts/prepare_ddi.py
```

Downloads use retries, a delay between requests, local caching and temporary files. Existing downloads are reused; remove a cached raw CSV to explicitly refresh it. Source URLs and file hashes are saved in `reports/ddinter_sources.json`. The original files, official terms and download-page HTML are stored under `data/raw/ddinter/`.

## Outputs

- `data/processed/ddi_interactions.csv`: unique unordered drug-pair/severity records with DDInter IDs, names, severity, source files, evidence-row count and a severity-conflict flag.
- `data/processed/ddi_interactions.csv.gz`: the same dataset compressed.
- `data/processed/ddi_interaction_observations.csv.gz`: original A/B ordering, all downloaded rows, source filename and one-based CSV row including the header. Preserves evidence even when files overlap.
- `data/previews/ddi_interactions_preview.csv`: the first 1,000 records for browsing in an editor.
- `reports/ddinter_summary.json`: actual downloaded coverage and severity counts.

The five original columns are `DDInterID_A`, `Drug_A`, `DDInterID_B`, `Drug_B`, and `Level`. These CSVs contain drug pairs and severity; they **do not contain mechanism descriptions, management recommendations or per-record literature citations**. The website has richer interaction detail pages, which would require a separate acquisition and validation step. Source website features must not be confused with fields present in the download.

An unordered key supports checking the same drug pair in either input order. It does not imply that a pharmacokinetic mechanism has no direction. Differing severity records are retained and flagged rather than silently merged into a fabricated severity.

## Coverage and use

The website describes a larger database than is necessarily covered by the eight published downloads. Use the measured local counts in `ddinter_summary.json`; do not claim that these files contain the entire advertised database. Products with no accepted ingredient mapping and drug pairs absent from these downloads remain unknown. This DDI dataset has not yet been mapped to the Macedonian registry.

For the graph, first resolve each Macedonian product to all its active ingredients, then link validated ingredient identities to DDInter IDs. Do not restrict DDI mapping to the products accepted by the SIDER pipeline: SIDER and DDInter coverage differ. Exact ingredient identity, combination products, chemical forms and ambiguous names require validation.

The source [terms](https://ddinter2.scbdd.com/terms/) state CC BY-NC-SA 4.0. Keep attribution and source provenance and follow the NonCommercial and ShareAlike conditions for derivatives. This source is appropriate to evaluate for the academic prototype, not a verified complete clinical decision system. Missing interaction records must never become “safe to combine” labels.

The v2 shared data bundle includes this DDI acquisition and its mappings. See the [README sharing instructions](../README.md#sharing-data-with-teammates) for all download links and the multipart import command. The older v1 bundle predates this acquisition.
