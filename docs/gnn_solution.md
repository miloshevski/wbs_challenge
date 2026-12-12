# Independent GraphSAGE severity solution

This implementation lives on `codex/gnn-severity`, independently of the other
GNN implementation. It predicts the four source-reported classes in
`challenge_spec.md`. `none_documented` means absence from the reference source,
not safety. Outputs are for research, not patient decisions.

## Reproduce

Run from this worktree. Keep all datasets and reports local:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-gnn.txt --index-url https://download.pytorch.org/whl/cpu
# For exact dependencies from the recorded Python 3.14 CPU run, use
# requirements-gnn.lock.txt instead.
.venv/bin/python scripts/gnn_dataset.py \
  --source /path/to/existing/data/processed --output data/gnn_challenge
.venv/bin/python -m unittest tests.test_gnn_dataset tests.test_gnn_severity -v
.venv/bin/python scripts/gnn_severity.py train
.venv/bin/python scripts/gnn_severity.py predict
# Run only after freezing the model/configuration:
.venv/bin/python scripts/gnn_severity.py evaluate
```

The dataset builder reads the existing product mapping, component mapping and
DDInter interaction CSVs. It does not modify or rebuild those source files.
Eligibility, Unknown exclusion, listing completeness across **all** source
records and 1:1 negative sampling follow the challenge specification. Split seed
2026 and per-class quotas produce an 80/20 train/test split. Coverage is retained
while selecting held-out pairs; the builder fails if exact quotas are impossible.
The manifest records source/output hashes, counts and leakage checks.

Test inputs use unambiguous registry brand IDs. Prediction also accepts Latin
and Cyrillic brand names when they resolve to exactly one ingredient. Unknown
and ambiguous names raise an error rather than silently selecting a drug. The
brand mapping includes those names; this is a deliberate extension of the draft
mapping schema. Generated test labels contain ingredient IDs for organiser audit
only. Never provide `test_labels.csv` to a participant container.

## Model and validation

Two mean-aggregation GraphSAGE layers, width 64, ReLU, dropout 0.2; a symmetric
MLP decoder receives elementwise products and absolute embedding differences.
Features are multi-hot ATC prefixes of lengths 1, 3, 4 and 5, plus log1p graded
training degree. The graph is undirected and uses only graded training edges;
`none_documented` is supervision only. Isolated nodes have zero neighbor means.
No drug names, online lookups, source severity attributes or hidden labels are
model features.

A stratified 10% validation split is taken from released training pairs with
seed 2026 and coverage retained. Validation pairs are absent from both the
message-passing graph and degree features. Adam uses learning rate 0.01 and
inverse-frequency weighted cross entropy, at most 200 epochs, stopping after
30 epochs without improvement in validation macro-F1. Seeds are 17, 42 and 2026.
Each seed's selected epoch count is used to refit a fresh model on all released
training pairs. Probabilities are averaged over the three refits. The fitting
command never opens test inputs or labels.

The ATC baseline is weighted multinomial logistic regression with symmetric ATC
product/difference features, implemented with a PyTorch linear layer and the
same validation/refit procedure. It excludes graph degree. Majority (actual
training majority, `none_documented`) and stratified random baselines are also
reported on validation. The draft's constant `moderate` example is not the
empirical majority in this dataset.

`reports/gnn/validation.json` records per-seed selected epochs, validation
metrics, ensemble scores, dependency versions and the training-file hash.
`reports/gnn/model.pt` contains the final graph, features and ensemble weights.
`reports/gnn/submission.jsonl` is challenge-format prediction output.
`reports/gnn/test_metrics.json` reports overall/public/private macro-F1,
per-class precision/recall/F1, confusion matrices and 1,000-resample stratified
95% bootstrap intervals (seed 2026). Missing, duplicate or invalid predictions
are rejected. Run the ATC baseline on the same test pairs with:

```bash
.venv/bin/python scripts/gnn_severity.py predict --kind atc_linear \
  --output reports/gnn/atc_submission.jsonl
.venv/bin/python scripts/gnn_severity.py evaluate \
  --predictions reports/gnn/atc_submission.jsonl \
  --output reports/gnn/atc_test_metrics.json
```

For a fair comparison between implementations, use **identical** `drugs.csv`,
`brand_to_drug.csv`, `train.csv`, `test_input.jsonl` and organiser labels, checking
file hashes. Matching class counts or seeds alone does not establish matching
splits. This implementation accepts an existing snapshot in these formats with
`--data`; the independent builder is optional. Freeze both configurations before
evaluating the common test. The local independent snapshot is a demonstration,
not evidence that one implementation beats the other.

## Container

```bash
docker build -f Dockerfile.gnn -t wbs-codex-gnn .
docker run --rm --network none --cpus 2 --memory 8g \
  -v "$PWD/data/gnn_challenge:/data:ro" -v "$PWD/reports/gnn:/output" \
  wbs-codex-gnn
# Use an allowlisted public-data directory for participant runs.
docker run --rm --network none --cpus 2 --memory 8g \
  -v "$PWD/data/gnn_challenge:/data:ro" -v "$PWD/reports/gnn:/output" \
  wbs-codex-gnn predict --data /data --model /output/model.pt \
  --input /data/test_input.jsonl --output /output/submission.jsonl
```

Image building requires network access for packages; training and prediction
run offline. The container definition is supplied separately from the existing
pipeline. The Docker build context excludes local data, reports, model weights and virtual
environments. The image definition has not been built in this workspace because
the local Docker daemon is inaccessible. The base pipeline does not acquire a mandatory PyTorch dependency;
GNN tests skip when its optional dependencies are absent.

## Interactive medicine-pair UI

From the independent worktree, with its generated snapshot and trained checkpoint:

```bash
cd /tmp/wbs-codex-gnn
make gnn-ui
# Or: .venv/bin/python -m webapp.gnn_server --port 8766
```

Open <http://127.0.0.1:8766/>. Search either selector by Latin or Cyrillic brand
name, active ingredient, registry product ID or ATC code; select a product in
each list, then click **Predict severity**. Products with identical names have
distinct registry IDs. Each selected product shows its ingredient and ATC codes.
The result displays the ensemble's predicted class and all four model class
scores. Scores are not calibrated probabilities of harm. The app rejects pairs
that map to the same ingredient because the model was trained on distinct-drug
pairs. Changing a selection clears the old prediction.

Search covers all 5,836 registry products when `registry_all.csv` is present.
The dataset builder exports this UI catalog automatically; rerun the builder to
add it to an older snapshot. Alternatively pass `--registry` pointing to an
existing full `ddi_product_mapping.csv`. The public model mapping still contains
only the 3,550 eligible products. Unsupported products remain searchable and
selectable for inspection, with reasons shown and prediction disabled. For
example, TYLOL HOT is a multi-ingredient product with an unknown route in the
snapshot. This UI change does not add combination-product support to the frozen
model or reinterpret route mappings.

The **Ingredient neighborhood** panel updates with either selection. Rectangles
represent registry products; circles represent model ingredient nodes. Unsupported
products have a separate dashed ingredient-description node, not an invented
model mapping. Solid edges connect selected ingredients to graded training
neighbors from the checkpoint graph; a dashed edge between supported selected
ingredients marks the pair being queried, not a source-confirmed interaction.
At most ten neighbors are displayed, prioritizing shared neighbors, with the
shown/total count displayed. Click or keyboard-activate a node for details; use
the zoom buttons and Reset view to inspect the drawing. This is training graph
context, not a causal explanation of the prediction. No hidden labels are read.

The server loads `reports/gnn/model.pt` once and performs actual CPU inference
with the frozen ensemble. It requires the generated `drugs.csv`,
`brand_to_drug.csv` and checkpoint, plus optional `registry_all.csv` for full search; it does not read hidden test labels or the
original knowledge-graph database. It serves local assets without CDNs and
binds only to localhost. Use `--data /path/to/snapshot --model /path/to/model.pt`
for different artifact locations, or `make gnn-ui GNN_PORT=8767` for another port.
This standalone app uses `webapp/gnn_static/`; it does not rebuild or modify the
existing medication explorer frontend. Stop it with Ctrl+C.
