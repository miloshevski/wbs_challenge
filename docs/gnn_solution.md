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

The app supports combination medicines by assessing the Cartesian product of
the two products' ingredient lists. Three ingredients versus two means six
cross-product pairs. It reports the highest predicted severity only when every
pair can be assessed. The class scores belong to the ingredient pair driving
that maximum, not to the whole product combination. This aggregation rule is
exploratory; the ingredient-pair benchmark does not validate combination-product
performance, route, dosage or formulation effects.

All registry products remain searchable, including unknown-route and combination
products. A route mismatch no longer blocks substance-identity exploration:
a unique identity candidate can be used with an explicit unvalidated-route note.
Ambiguous identities, complex descriptions and unknown substances are not
silently resolved. The mapping uses existing component records and documented
synonyms, with no fuzzy matching or salt stripping.

The broader app graph is trained separately from the challenge reference. Build
its local artifacts using the original prepared source exports:

```bash
.venv/bin/python -m scripts.build_gnn_products \
  --source /path/to/existing/data/processed
.venv/bin/python scripts/gnn_severity.py train \
  --data data/gnn_products --output reports/gnn_products \
  --seeds 42 --epochs 100 --patience 20
make gnn-ui
```

The product builder resolves the original registry component identities, expands
the ingredient-node set, and selects training labels from source interactions
among those nodes. ATC features come from single-ingredient registry products;
combination ATC codes are not assigned to their components. `Unknown` labels
remain excluded. Negative sampling uses the listing-completeness control.
The original benchmark test pairs are excluded by mapping its public test inputs
back to ingredients; the builder never reads hidden test labels. A generated
manifest audits protected pairs, class counts, mappings and source hashes.
The expanded app run uses seed 42, up to 100 epochs and patience 20, separately
from the reference's three-seed configuration. Its validation result is recorded
in `reports/gnn_products/validation.json`; the old reference score does not
measure this model's performance.

Open <http://127.0.0.1:8766/>. Search by Latin or Cyrillic brand name, active
ingredient, registry product ID or ATC code. Select both medicines and click
**Assess medicines**. Results include every assessed ingredient pair, missing
mappings, shared ingredients and route/combination qualification notes.
If some pairs are unresolved, the heading says **Partial assessment** and no
overall severity is assigned. Shared ingredients are listed separately because
self-interaction, duplicate exposure and dosage are outside this classifier.
Even wholly unresolved products return their mapping/coverage details rather
than fabricated predictions.

The **Ingredient neighborhood** panel draws each product linked to every
resolved ingredient node and each unresolved component description. Solid edges
show graded training neighbors from the checkpoint; dashed query edges mark
cross-product ingredient pairs, not source-confirmed interactions. At most ten
neighbors are displayed, prioritizing shared neighbors. Click or keyboard-
activate nodes to inspect them; use the zoom buttons to inspect the drawing.
This is graph context, not a causal explanation of the prediction.

When both product artifacts exist, `make gnn-ui` selects `data/gnn_products` and
`reports/gnn_products/model.pt`. Otherwise it uses the original reference
artifacts. To select them explicitly:

```bash
.venv/bin/python -m webapp.gnn_server \
  --data data/gnn_challenge --model reports/gnn/model.pt --port 8766
```

The server serves local assets without CDNs, binds only to localhost and never
reads hidden test labels. The app uses `webapp/gnn_static/` and does not rebuild
the existing medication explorer. Stop it with Ctrl+C. All data, weights and
reports remain ignored by Git.

## Search, evidence and graph navigation

Search transliterates Macedonian Cyrillic to Latin for brand names and ingredient
names, normalizes case, spacing and punctuation, and matches each query token.
For example, `ибупрофен` finds products containing `ibuprofen`; both `тилол хот`
and `TYLOL HOT` find the registry product. This is text search only: substance
mapping rules and model inputs are unchanged. The UI module's pure search and
viewport helpers have standalone checks:

```bash
node --test tests/test_gnn_ui_utils.mjs
```

Assessment results are displayed in three separate sections:

- **Model prediction:** frozen GraphSAGE class scores and ingredient-pair predictions.
- **Source evidence:** local DDInter ingredient records, their original grade,
  source filenames, record count, download-page link and snapshot fingerprint.
  `Unknown` is shown as an ungraded record. A missing record is an explicitly
  incomplete source lookup, not a negative interaction finding. Evidence does
  not overwrite model predictions or provide generated mechanisms/advice.
- **Missing coverage and mapping limits:** mapped/unmapped ingredients, unassessed
  and shared-ingredient pairs, route qualifications and source lookup states.

Rerunning the product builder creates ignored `source_evidence.csv` and
`protected_pairs.csv` artifacts alongside the model data. Source evidence is
read by the explorer only; neither training nor inference uses it as a model
input. Protected benchmark pairs are excluded from the evidence export and
additionally blocked by the lookup service. The UI says **Withheld benchmark
pair**, without exposing the label. A deployment without the evidence file says
**Evidence not loaded**, independently of the GNN result. Do not distribute the
explorer evidence artifact as a participant feature file.

Graph navigation includes background dragging to pan, wheel/button zoom,
**Fit view**, keyboard panning/zoom, and a 10/25/50 neighbor selector. Select
an ingredient node to highlight its connections, then click **Explore selected
ingredient** to expand its training neighborhood. **Back** restores the previous
focus; **Selected medicines** returns to the original product context. Changing
a medicine clears previous assessment panels and graph navigation history.
The displayed graph remains a training graph, separate from source-evidence
lookup; it contains no protected benchmark labels.

## Learned ingredient vectors in 3D

The **Ingredient embeddings in 3D** panel displays the actual 64-dimensional
outputs of the trained GraphSAGE encoder, projected to three PCA axes. This is
separate from the training-edge neighborhood diagram. The projection uses only
model vectors; source labels and protected test labels are not inputs.

The backend centers the encoder vectors, computes an SVD, fixes each principal
axis sign deterministically and reports explained variance for all three axes
and their sum. Degenerate dimensions are padded with zero, not invented jitter.
For an ensemble, each encoder has its own selectable projection: independently
trained coordinate systems are not averaged. Projection data is computed once
when the app starts and is served at `GET /api/embeddings`.

Drag the canvas to rotate the 3D camera, Shift-drag to pan, and scroll or use the
buttons to zoom. Arrow keys rotate and 0 resets the view. Cyrillic/Latin search
highlights matching ingredients, and the native ingredient selector provides a
keyboard alternative to clicking points. The two medicine selectors highlight
all mapped ingredients with orange/cyan outlines (purple when shared).
Unresolved ingredient identities have no model vector and are counted as absent
from the plot. Colors indicate the first ATC group, not predicted severity.

Selecting a point displays its ID, ATC codes, training degree and PCA coordinates,
plus its five nearest ingredients using Euclidean distance in the **original
64D encoder space**. Optional lines join those neighbors in the projection;
they are similarity links, not source interaction edges. Clicking a neighbor
inspects that ingredient. Projection distances can distort the original geometry,
and proximity does not establish an interaction or its severity.

The renderer implements a perspective camera with real 3D rotations and depth
ordering on a local canvas, with no external scripts or network dependencies.
Geometry, depth picking and projection calculations are covered by:

```bash
.venv/bin/python -m unittest tests.test_gnn_embeddings -v
node --test tests/test_embedding_math.mjs tests/test_gnn_ui_utils.mjs
```
