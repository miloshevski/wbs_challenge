# Macedonian Drug Side Effects

A local Python pipeline mapping medicines from the North Macedonian registry to SIDER drugs, adverse effects, indications and reported frequencies. This project prepares and validates data; it does not train a model.

> **Team members: start with [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md); to submit, follow [docs/SUBMISSION.md](docs/SUBMISSION.md).** The guide
> covers setup, the apps, our severity challenge, the data split, the benchmark
> (private macro-F1 0.7979) and the leakage rules.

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
webapp/                        # Local web explorer: stdlib backend + static UI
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
make serve      # Web explorer for the medication graph at http://127.0.0.1:8765/
make onsides    # Download OnSIDES label side effects (CC BY 4.0)
make risk       # Side-effect-based interaction-risk baseline (research signal only)
```

The web explorer needs the knowledge graph (`make graph` or the v2 data bundle).
See [docs/web_explorer.md](docs/web_explorer.md). The risk baseline is described in
[docs/interaction_risk.md](docs/interaction_risk.md).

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

Current snapshot: **v2**, including the original data, DDI inputs/mappings, 2,478 full study records, graph exports, SQLite databases, previews and reports. It contains 2,703 files and restores the complete local `data/` and `reports/` layout. The 151,803,126-byte archive is split because the connected Drive uploader limits each file to 100 MiB.

Download **all three files into the same folder**, preserving their names:

| File | Size | Download |
| --- | ---: | --- |
| `wbs-data-v2.parts.json` | 518 bytes | [Manifest](https://drive.google.com/file/d/1YrIFd25Q-u5Wawln_fZ0cmhpTUw-RtlQ/view) |
| `wbs-data-v2.zip.part001` | 83,886,080 bytes | [Part 1](https://drive.google.com/file/d/1oIHaDqRZQeWmgrwa2fdUn4qoju_R2AHe/view) |
| `wbs-data-v2.zip.part002` | 67,917,046 bytes | [Part 2](https://drive.google.com/file/d/1fnIsYhKhSvRvoAeuUBh1RpEXCgFIy1xm/view) |

Access is restricted: the connected Sorsix account owns the files and `milosevskialeksandar18@gmail.com` has reader access. The owner must grant access to teammates. No public link sharing is enabled. Drive-side SHA-256 checksums were verified against the local files after upload.

Clone/pull the latest repository code, including multipart importer commit `bd5eaa8` or later. From the clone's root, run:

```bash
python scripts/data_bundle.py import ~/Downloads/wbs-data-v2.parts.json
```

The command does not download files: it checks each downloaded part, automatically reassembles the ZIP, verifies the complete archive and each contained file, and restores the project folders. Do not unzip the individual parts. No v1 bundle is needed. The archive SHA-256 is `c7ccba66452e4f05cbdd22d3879894ea41f63659d6bd4dbdfeadef367b68dbfb`.

On Windows, use `py` if that is your Python launcher, with a quoted path such as `py scripts/data_bundle.py import "C:\Users\YourName\Downloads\wbs-data-v2.parts.json"`. The import uses only the standard library and refuses to overwrite differing local files. Identical existing files can be reused. Install the project dependencies afterward to run the analysis scripts.

Check the imported data after dependency installation:

```bash
make test
make validate-graph
```

To prepare a new snapshot after changing the data:

```bash
make data-bundle DATA_BUNDLE=dist/wbs-data-v3.zip
make split-bundle DATA_BUNDLE=dist/wbs-data-v3.zip
```

Upload the parts and `.parts.json` manifest and update the shared links/version in the repository. The full ZIP remains available locally, and can also be imported directly. The adjacent `.sha256` file records the archive checksum; a per-file manifest is included inside the ZIP. These manifests detect accidental corruption; they are not cryptographic signatures proving who created a bundle.

Commit code, tests, documentation, dependency files and `config/ingredient_aliases.json`. Datasets, previews, SQLite, caches, reports and `.venv/` are excluded by `.gitignore`. A fresh clone requires the source files above before running the pipeline.

SIDER associations are drug-level label evidence. Product formulation and strength equivalence have not been validated. Uncertain mappings and unusable frequencies are not silently accepted, and missing frequencies are not zero-risk labels. No private evaluation dataset or model is included.

## Interaction-severity challenge (official)

The challenge submitted under the course rules is specified in
[docs/challenge_spec.md](docs/challenge_spec.md):

- **Release v1:** `make challenge-data` builds it, with a leakage audit.
- **Public data:** [GitHub release `challenge-data-v1`](https://github.com/miloshevski/wbs_challenge/releases/tag/challenge-data-v1)
  and a [public Drive folder](https://drive.google.com/drive/folders/1aWvtJsA3sMWnKuA-2YJvU_hDzWQyJgtV),
  with DCAT-AP metadata (`scripts/build_dcat_catalog.py`).
- **Scoring:** `scripts/evaluate_submission.py`.
- **Reference solution:** an ensemble of the GraphSAGE (`scripts/gnn_reference.py`) and
  Stefan's R-GCN (`scripts/rgcn_solution.py`). It is run by `scripts/ensemble_solution.py`
  (`make challenge-reference`) and packaged as `Dockerfile.reference`. Its private macro-F1 is
  0.798.
- **Severity page:** `/gnn.html` in `make serve`.
- **Members alone:** GraphSAGE 0.761 (`make challenge-gnn`) and R-GCN 0.777
  (`make challenge-rgcn`, `Dockerfile.rgcn`); see [docs/rgcn_solution.md](docs/rgcn_solution.md).

## Alternative GNN pipeline (not the challenge reference)

The pipeline below was developed independently. Its own split contains the
coverage shortcut described in `docs/review_codex_gnn_main.md`, so its scores
are not comparable with the official reference.

The CPU GraphSAGE severity reference, audited challenge snapshot builder,
ATC baseline and offline submission CLI are documented in
[docs/gnn_solution.md](docs/gnn_solution.md). Install its optional
`requirements-gnn.txt` separately from the existing data pipeline.

To try the trained Codex GNN interactively, run `make gnn-ui` in its independent
worktree and open <http://127.0.0.1:8766/>. Select two medicines to see the predicted
severity and model class scores. The snapshot and trained checkpoint must exist;
see the GNN instructions above for setup.
