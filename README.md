# Macedonian Drug Side Effects

A local Python pipeline mapping medicines from the North Macedonian registry to SIDER drugs, adverse effects, indications and reported frequencies. This project prepares and validates data; it does not train a model.

## Project layout

```text
config/
  ingredient_aliases.json       # Reviewed synonyms with source URLs
docs/
  methodology.md               # Outputs, matching rules and frequencies
  sider-format.txt             # Original SIDER format documentation
scripts/
  build_dataset.py             # Normalize, match and export datasets
  validate_dataset.py          # Check database and target consistency
  report.py                    # Generate the integration report
  split_csv.py                 # Create small CSV parts and a preview
  check_sources.py             # Optional cached online source audit
  data_bundle.py               # Package/import checksum-verified shared data
tests/
  test_integration.py
data/                          # Local only; ignored by Git
  raw/
    macedonian/lekovi.csv
    ddinter/                   # Published DDI source files and terms
    sider/                     # Canonical downloaded filenames
      extracted/               # Optional decompressed source copies
  intermediate/                # SQLite database and source audit cache
  processed/                   # Complete integrated datasets
  previews/                    # Small preview and numbered CSV parts
reports/                       # Generated reports, statistics and logs; ignored
dist/                          # Versioned data ZIPs for sharing; ignored
Makefile
requirements.txt
requirements.lock.txt
```

## Setup and source data

Use Python 3.10 or newer and run commands from the project root:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.lock.txt` records the versions used for the original run. Use it instead of `requirements.txt` when you need those exact versions and compatible Python/platform packages are available.

Place the Macedonian registry CSV at `data/raw/macedonian/lekovi.csv`. The exact source dataset URL and license still need to be recorded before redistribution.

Place these files from the [official SIDER download page](https://sideeffects.embl.de/download/) in `data/raw/sider/`:

```text
drug_names.tsv
drug_atc.tsv
meddra_all_se.tsv.gz
meddra_freq.tsv.gz
meddra_all_indications.tsv.gz
```

If your browser adds a suffix such as `(1)`, rename the file to its canonical name. The pipeline reads gzip files directly; extraction is optional. The original SIDER README is preserved in `docs/sider-format.txt`.

## Run

```bash
make pipeline   # Build datasets, validate them and generate a report
make test       # Run the rule tests
make preview    # Create a 1,000-row preview and 10,000-row CSV parts
```

Without `make`, the equivalent commands are:

```bash
.venv/bin/python scripts/build_dataset.py
.venv/bin/python scripts/validate_dataset.py
.venv/bin/python scripts/report.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/split_csv.py
```

`make check-sources` optionally checks official URLs and caches the registry HTML audit. It does not download the full datasets. Remove a URL's cached JSON in `data/intermediate/source_checks/` to retry it.

## Which file to open

To check the current work:

```bash
git status --short          # Uncommitted code/documentation changes
git log --oneline -5        # Recent completed steps
make test                  # Regression tests
make validate-graph        # Source, mapping, study and graph checks
```

Read `reports/medication_kg_report.md` for measured coverage and limitations, and `reports/medication_kg_validation.json` for individual checks. These generated files are local and also included in the shared data bundle. To inspect an example product pair:

```bash
.venv/bin/python scripts/check_medication_pair.py MKROW000172 MKROW000517
```

For drug–drug interactions, see [the DDI source guide](docs/ddi.md). Download with `scripts/download_ddi.py`, then prepare with `scripts/prepare_ddi.py`. The DDI acquisition is separate from the SIDER side-effect pipeline.

For supporting interaction-study evidence with posted results, run `make clinicaltrials`. Full JSONs, a study index and candidate evidence nodes are described in [the ClinicalTrials.gov guide](docs/clinicaltrials.md). These are study-evidence candidates requiring review; the acquisition does not create confirmed DDI edges.

To map DDI entities to registry products and link study evidence candidates, run `make graph`. See [the knowledge graph guide](docs/knowledge_graph.md) for the product mappings, graph exports, review rules, validation and product-pair lookup. Start with `data/previews/ddi_study_pair_evidence_preview.csv` or `data/previews/ddi_registry_interactions_preview.csv` for small files.

For browsing in VS Code, start with `data/previews/macedonian_side_effects_preview.csv`. The complete dataset is split into numbered files under `data/previews/macedonian_side_effects_parts/`. Avoid opening the full uncompressed datasets in the editor.

| File in `data/processed/` | Purpose |
| --- | --- |
| `macedonian_side_effects.csv.gz` | Main medication-to-side-effect dataset |
| `macedonian_frequency_observations.csv.gz` | Original frequencies, ranges and placebo indicators |
| `frequency_targets.csv` | Consistent usable drug–effect frequency classes |
| `product_matches.csv` | Every registry product and matching evidence |
| `match_candidates.csv` | Possible SIDER entities for manual review |
| `review_required.csv` | Products without an accepted mapping |
| `macedonian_indications.csv.gz` | Conditions medicines treat, separate from side effects |

See [the methodology](docs/methodology.md) for matching and frequency rules. The local `reports/integration_report.md` contains coverage, limitations, licensing findings and competition feasibility. Source hashes are recorded in `reports/source_manifest.json`.

## Repository contents

### Sharing data with teammates

Keep the code in Git and distribute a versioned ZIP through Drive. The ZIP contains all local `data/` and `reports/` files, including raw inputs, generated outputs, SQLite, previews and caches, plus a SHA-256 manifest. It does not contain the virtual environment or code.

Current snapshot: [wbs-data-v1.zip on Google Drive](https://drive.google.com/file/d/1N9u0HdTyHX6RLlLQLLmkzNIt57TO_UPZ/view). Access must be granted to each teammate by the file owner. Archive size: 72,209,897 bytes. SHA-256: `ccdf9761d7d72a29f49b2d1231c01b128fdfe42b8c80fdc3cc3ab3237be60d20`.

After cloning the repo and downloading `wbs-data-v1.zip`, run from the clone's root:

```bash
python scripts/data_bundle.py import /path/to/Downloads/wbs-data-v1.zip
```

On Windows, use `py` if that is your Python launcher. The import uses only the standard library, restores the directory layout, verifies every file's size and checksum before installation, and refuses to overwrite differing local files. Install the project dependencies afterward to run the analysis scripts. Identical existing files can be reused.

To prepare a new snapshot after changing the data:

```bash
make data-bundle DATA_BUNDLE=dist/wbs-data-v2.zip
```

Upload the new ZIP and update the shared link/version in the repository. The adjacent `.sha256` file records the archive checksum; the per-file manifest is included inside the archive. The import manifest detects accidental corruption; it is not a cryptographic signature proving who created a bundle.

Commit code, tests, documentation, dependency files and `config/ingredient_aliases.json`. Datasets, previews, SQLite, caches, reports and `.venv/` are excluded by `.gitignore`. A fresh clone requires the source files above before running the pipeline.

SIDER associations are drug-level label evidence. Product formulation and strength equivalence have not been validated. Uncertain mappings and unusable frequencies are not silently accepted, and missing frequencies are not zero-risk labels. No private evaluation dataset or model is included.
