# Dataset structure and matching methodology

## Outputs

| File in `data/processed/` | Purpose |
| --- | --- |
| `macedonian_side_effects.csv.gz` | Main integrated dataset: product, ingredient, ATC, strength, form, SIDER flat/stereo IDs and MedDRA preferred-term adverse effect. |
| `macedonian_frequency_observations.csv.gz` | Matched product/effect frequency observations, including original labels, numeric bounds, placebo flag, source row and optional class. Multiple observations are intentional. |
| `frequency_targets.csv` | One row per SIDER flat/stereo/effect key with a consistent usable non-placebo class across **all** observations for that key. Join to products via `product_matches.csv`. |
| `product_matches.csv` | Every original registry column, local product ID, source CSV row, status, accepted flag and evidence. |
| `match_candidates.csv` | Every candidate entity and ingredient, alias, ATC and brand evidence. |
| `review_required.csv` | Products without an accepted link, including unmatched records. |
| `macedonian_indications.csv.gz` | Preferred-term indications, kept separate from adverse effects. |

Pandas reads compressed CSVs directly:

```python
import pandas as pd
effects = pd.read_csv('data/processed/macedonian_side_effects.csv.gz', dtype=str)
frequencies = pd.read_csv('data/processed/macedonian_frequency_observations.csv.gz', dtype=str)
```

`data/intermediate/integration.sqlite` stores all raw SIDER rows, including lowest-level terms and indications, registry rows, candidates, accepted mappings and the derived tables. Use it to inspect source evidence without joining large CSVs in memory. Frequency `source_row` is a one-based TSV row; registry `source_csv_row` includes the CSV header. Flat and stereo identifiers are distinct and retained as supplied; they are never converted into each other.

## Matching rules

An **Exact match** means equality of the complete normalized ingredient description plus a shared full seven-character ATC code. It establishes drug-entity evidence, not equivalence of product formulation. Punctuation, case and combination order are normalized; salts, stereoisomers and brand names are not silently treated as equivalent.

A **Probable match** is accepted when the complete ingredient key identifies exactly one SIDER drug and no competing ATC candidate exists, or a documented ingredient synonym and ATC agree. The versioned `config/ingredient_aliases.json` includes source URLs. ATC-only or brand-only probable matches remain unaccepted. An **Ambiguous match** includes conflicting evidence, multiple plausible entities, and unresolved combinations; it is never accepted. **Unmatched** means no candidates from the implemented rules, not proof that SIDER lacks an equivalent drug.

The primary ATC field is `code`. `extended_atc` is retained but does not drive matching because it contains local suffixes, missing values and inconsistencies. No fuzzy name matching or partial combination matching is used. Many products may map to the same SIDER entity. All competing candidate relationships are exported for review.

SIDER has no product-level strength, route or formulation metadata in these files. Every match has `formulation_validated=0`. Transferred associations are drug-level label evidence; they are not validated Macedonian product-specific side effect rates. Combination products only qualify if the entire ingredient description agrees with the SIDER entity; component profiles are not combined into a synthetic combination profile.

## Frequencies

Classes 1–5 correspond to `<0.0001`, `[0.0001,0.001)`, `[0.001,0.01)`, `[0.01,0.1)`, and `>=0.1`, using proportions. Exact numeric observations and ranges wholly inside a bin are usable. Recognized categorical bands use an exclusive upper cutoff only when their actual SIDER bounds align with the target definition. All numeric ranges otherwise retain inclusive endpoints.

SIDER's `common`/`frequent` bounds are `0.01–1`, and `rare` bounds are `0–0.001`: they span classes and remain unclassified. `postmarketing` remains unknown regardless of its stored bounds. Invalid bounds remain unclassified. A reported `0%` is retained as a reported observation and falls in class 1; it is not evidence that true risk is zero. Missing frequency data are never filled with zeros. Placebo rows remain in the observations export and cannot create targets.

The target file excludes a drug/effect key if any non-placebo preferred-term observation is unknown or if usable observations disagree. There is no median or majority imputation. This conservative selection changes the class distribution and must be described when evaluating a model. Source label documents, trial population, dose and observation duration are not available in these frequency files, so repeated observations cannot be further reconciled.

See `reports/integration_report.md`, `reports/summary.json` and `reports/validation.json` for measured coverage, quality findings, source licensing and competition feasibility. No model, train/test split or private evaluation dataset is produced.
