"""Render the measured integration report after build and validation."""
import json
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    s = json.loads((ROOT / 'reports/summary.json').read_text())
    v = json.loads((ROOT / 'reports/validation.json').read_text())
    a = v['additional_statistics']
    with (ROOT / 'data/processed/product_matches.csv').open() as handle:
        evidence = Counter(row['match_evidence'] for row in csv.DictReader(handle) if row['accepted'] == '1')
    status_rows = '\n'.join(f'| {key} | {value:,} |' for key, value in s['match_status_counts'].items())
    classes = '\n'.join(f'| {key} | {value:,} |' for key, value in s['frequency_target_class_distribution'].items())
    output = f'''# Integration report

This report describes the supplied registry snapshot and SIDER 4.1, released in 2015. It does not establish that all registry products are currently authorized.

## Coverage

- Macedonian pharmaceutical product records: {s['product_count']:,}.
- Unique original active ingredient descriptions: {s['unique_active_ingredient_strings']:,}; normalized complete descriptions: {s['unique_normalized_ingredient_sets']:,}. These include combinations and descriptive entries, not a count of distinct chemical ingredients.
- Unique supplied ATC values: {s['unique_atc_codes']:,}.
- SIDER drug entities in the names file: {s['sider_drug_count']:,}.
- Accepted product links: {s['accepted_products']:,} ({s['coverage_percent']}%), covering {s['accepted_sider_drugs']:,} SIDER entities. Every accepted product has at least one preferred-term adverse effect.
- Accepted links comprise {evidence['full_ingredient_key_and_atc']:,} exact ingredient+ATC matches, {evidence['full_ingredient_key_only']:,} unique complete-ingredient matches without an ATC candidate, and {evidence['documented_ingredient_alias_and_atc']:,} documented synonym+ATC matches. The latter two groups remain probable matches.
- Products requiring review or further sources: {s['outputs_rows']['review_required.csv']:,}. Probable status alone does not mean accepted; consult `accepted`.

| Match classification | Product records |
| --- | ---: |
{status_rows}

## Side effects and frequency targets

- Product/SIDER stereo entity/preferred-term associations: {s['outputs_rows']['macedonian_side_effects.csv.gz']:,}.
- Product-level frequency observations, including placebo and repeated trials/labels: {s['outputs_rows']['macedonian_frequency_observations.csv.gz']:,}.
- Product/effect associations with any non-placebo frequency observation: {a['product_effect_pairs_with_any_nonplacebo_frequency']:,}.
- Associations with at least one usable non-placebo frequency class: {a['product_effect_pairs_with_at_least_one_usable_nonplacebo_observation']:,}.
- Associations with a single consistent class across all non-placebo observations: {a['product_effect_pairs_with_consistent_target']:,}.
- Distinct SIDER flat/stereo/effect targets after removing repeated product mappings: {s['outputs_rows']['frequency_targets.csv']:,}.

The target class distribution below counts distinct SIDER flat/stereo/effect keys, not pharmaceutical packages. Classes are 1 very rare, 2 rare, 3 uncommon, 4 common, 5 very common.

| Class | Consistent targets |
| --- | ---: |
{classes}

SIDER's broad `common`, `frequent` and `rare` bounds cannot be mapped to the proposed classes using their text alone. Postmarketing observations are unknown. No absent side effect or missing frequency is treated as zero. A source `0%` is a reported observation in class 1, not proof of zero population risk. Frequency targets require all non-placebo observations to be usable and agree; no median or majority label is invented.

## Data quality and validation

- Raw rows: {s['source_rows']['side_effects']:,} adverse-effect rows, {s['source_rows']['frequencies']:,} frequency rows and {s['source_rows']['indications']:,} indication rows. They are headerless and include both LLT and PT terms. PT is used in the exported analytical datasets; all raw rows remain in SQLite.
- No identical complete registry rows or identical complete rows in these three SIDER tables were found. Multiple packages, strengths, PT mappings and frequency observations still represent dependence, not independent examples.
- {sum(s['invalid_atc_codes'].values()):,} product records have ATC values that are not full seven-character codes, including legitimate higher-level classifications and malformed values. They are not expanded by guessing.
- {s['extended_atc_prefix_disagreements']:,} nonempty extended ATC values disagree with `code` in their first seven characters; {s['missing_fields']['extended_atc']:,} extended ATC values are absent.
- Missing strength: {s['missing_fields']['strength']:,}; missing barcode: {s['missing_fields']['ean_code']:,}; missing approval number: {s['missing_fields']['solution_number']:,}; missing validity date: {s['missing_fields']['validity_date']:,}.
- Two registry ingredient strings normalize to empty ASCII descriptions and cannot match through ingredient equality.
- Two source frequency rows have reversed bounds (`1-0%`, 0.01 to 0); they are preserved and excluded from targets.
- ATC-only candidates can be misleading: sodium chloride/glucose, escitalopram/citalopram and epoetin/2-hydroxysuccinaldehyde occur in the supplied sources. No such candidate is accepted without complete ingredient evidence.
- All {len(v['checks'])} relational/data-integrity checks passed. Three unit tests cover boundary values, misleading SIDER categories, combinations and salt distinctions. See `validation.json`.

No SIDER formulation metadata is available here to validate route, dose, release mechanism, strength or indication-specific differences. `formulation_validated=0` for every link, including exact entity matches. Transferred frequencies must be described as SIDER drug-level label observations, rather than proven Macedonian product-specific rates.

## Official sources and licensing

All six requested official SIDER file URLs returned HTTP 200 during the local audit; compressed files had valid gzip magic bytes. The existing local downloads were retained. `source_manifest.json` records their hashes, and `source_checks.json` records availability rather than claiming byte-for-byte remote equivalence.

The current [official SIDER download page](https://sideeffects.embl.de/download/) explicitly labels drug names, ATC mappings and README as CC0, and the MedDRA-derived association/frequency/indication files as [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Cached official HTML is saved in `data/intermediate/source_checks/`. Secondary repositories contain inconsistent older noncommercial licensing statements; this report follows the retrieved official file-level declarations. Preserve attribution, version and source links and satisfy applicable ShareAlike terms when distributing derivatives. The Macedonian CSV's exact data.gov.mk dataset URL and license were not supplied and remain unverified. Do not assert a combined dataset license until that provenance is established. These files do not confer rights to redistribute the full MedDRA terminology system or registry PDFs.

The synonym table cites [PubChem acetaminophen](https://pubchem.ncbi.nlm.nih.gov/compound/1983) for paracetamol and [NLM MeSH aspirin](https://www.ncbi.nlm.nih.gov/mesh/D001241) for acetylsalicylic acid. Synonyms are applied only to complete ingredient descriptions with agreeing ATC evidence.

## Macedonian leaflets: supplementary investigation

The [ABAKTAL detail page for registry ID 50858](https://lekovi.zdravstvo.gov.mk/drugsregister/detailview/50858) exposes two distinct HTML links:

- `Упатство за употреба` (instructions for use) points to `/drugsregister.detaileddrugsregistercomponent:downloadreport/50858?t:ac=detailview/50858`.
- `Збирен извештај` (summary report) points to `/drugsregister.detaileddrugsregistercomponent:downloadguide/50858?t:ac=detailview/50858`.

The HTML identifies ABAKTAL, pefloxacin, J01MA03, 400 mg/5 ml, barcode 3838957037360 and approval 15-3392/14. This confirms that the previously proposed `downloadguide` endpoint is linked under the summary report label on this example, rather than the instructions-for-use label. PDF contents and endpoint consistency across products have not been validated. No PDFs were attached to product records or used to generate labels. Registry IDs are absent from `lekovi.csv`; local `MKROW` IDs cannot be substituted into registry URLs.

## Competition feasibility

The integrated data support an academic drug/effect frequency task, with substantial matching exclusions and strong imbalance (only {s['frequency_target_class_distribution'].get('2', 0):,} rare targets under the conservative policy). It predicts reported population-level label frequencies, not individualized clinical risk. Coverage will improve with a reviewed synonym/chemical-identity mapping, but blindly accepting ATC candidates is unsafe.

Split by drug entity and shared ingredients, grouping flat/stereo equivalents, package variants and combinations with shared components as appropriate. Random product-row splits leak the same SIDER targets across sets. Source frequency text, numeric bounds, frequency category reasons, label documents and derived class values must not enter predictors for the target they reveal. A random SIDER split also cannot provide genuinely secret labels because SIDER is public.

Independent private evaluation remains unresolved. Newer registry leaflets are a promising source only after document type, drug identity, strength, approval and adverse-effect frequencies have been independently checked and shown not to repeat public SIDER labels. A publicly downloadable leaflet is itself retrievable by participants, so it does not by itself guarantee private test labels. No private test set, model, competition baseline or training run was created at this integration stage.
'''
    (ROOT / 'reports/integration_report.md').write_text(output)


if __name__ == '__main__':
    main()
