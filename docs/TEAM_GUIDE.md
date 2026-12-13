# Team guide: medication knowledge graph and severity challenge

This guide is the starting point for the team. It explains what is in the
repository, how to run it, our challenge for the course (ВБС 26/27), the data
split, the benchmark and the rules to follow so we don't leak test data.
Details live in the linked documents.

> **Safety.** This is a research prototype. A missing interaction record,
> an unmapped ingredient or a `none_documented` prediction never means a
> combination is safe. Nothing here is clinical advice.

---

## 1. What the project does

1. **Knowledge graph.**
   - **Medicines:** North Macedonian registry products are mapped to active
     ingredients and to DDInter 2.0 drugs.
   - **Interactions:** documented drug–drug interactions with their source
     severity.
   - **Studies:** candidate ClinicalTrials.gov studies, all *pending review*.
   - Every link keeps its source and its uncertainty. See
     [knowledge_graph.md](knowledge_graph.md).
2. **Interaction explorer:** a web app to check a proposed medicine against
   current medicines (`make serve`). See [web_explorer.md](web_explorer.md).
3. **Side-effect risk signal:** an exploratory model using OnSIDES label side
   effects. It is shown separately from documented records. See
   [interaction_risk.md](interaction_risk.md).
4. **Our challenge:** predict the source-reported severity of medicine pairs,
   with a graph neural network as the preferred technology. The full
   specification is [challenge_spec.md](challenge_spec.md).

---

## 2. Repository map

```text
docs/            Documentation (start with this file and challenge_spec.md)
scripts/         Data pipeline, challenge build, models, evaluator, packaging
webapp/          Local backend (Python stdlib) + React/Vite frontend (built into webapp/static)
webapp/gnn_*     Alternative GNN app (Codex pipeline), served by make gnn-ui
tests/           Python (unittest) and Node tests
config/          Reviewed ingredient synonyms and search configuration
Dockerfile.reference   Official challenge reference container (GraphSAGE + R-GCN ensemble)
Dockerfile.gnn         Container for the alternative Codex pipeline
data/ reports/ dist/   Local only, ignored by Git
```

---

## 3. Setup

```bash
git clone https://github.com/miloshevski/wbs_challenge.git
cd wbs_challenge
python -m venv .venv
.venv/bin/pip install -r requirements.txt
# Optional, for GNN code (CPU only):
.venv/bin/pip install -r requirements-gnn.txt --index-url https://download.pytorch.org/whl/cpu
```

**Data is not in Git.** There are two ways to get it:

| You need | Get it from |
| --- | --- |
| Only the **challenge data**, to build a solution | [GitHub release `challenge-data-v1`](https://github.com/miloshevski/wbs_challenge/releases/tag/challenge-data-v1) or the [public Drive folder](https://drive.google.com/drive/folders/1aWvtJsA3sMWnKuA-2YJvU_hDzWQyJgtV): `wbs-severity-v1-public.zip` |
| The **full pipeline** (graph, explorer) | The v2 data bundle (links and import command in the [README](../README.md#sharing-data-with-teammates)), then `make graph` |

The v2 bundle predates the challenge, OnSIDES and the route fix.
- **After importing,** run `make graph` to rebuild the graph with the current
  code.
- **For the side-effect signal,** run `make onsides` and `make risk`.

The **hidden test labels** are kept by the organiser only. Never ask for them
or commit them.

---

## 4. Running the apps

| App | Command | URL | Needs |
| --- | --- | --- | --- |
| Interaction explorer + GNN severity page | `make serve` | http://localhost:8765/ and `/gnn.html` | graph data; the GNN page also needs `data/challenge/v1` and `make challenge-gnn`. The page shows the GraphSAGE member only, not the full reference ensemble. |
| Alternative Codex GNN app (neighbourhood graph, 3D embeddings) | `make gnn-ui` | http://localhost:8766/ | its own artifacts, built as below |

Build the Codex app's artifacts once, from the repository root:

```bash
.venv/bin/python scripts/gnn_dataset.py --source data/processed --output data/gnn_challenge
.venv/bin/python scripts/gnn_severity.py train
.venv/bin/python -m scripts.build_gnn_products --source data/processed
.venv/bin/python scripts/gnn_severity.py train --data data/gnn_products --output reports/gnn_products --seeds 42 --epochs 100 --patience 20
```

Stop either app with Ctrl+C. Both bind to localhost only.

---

## 5. Our challenge in one page

**Task:** given two registry brand names, predict one of `none_documented`,
`minor`, `moderate` or `major`. `none_documented` means *no record in the
source*, not "safe".

**Input** (one JSON object per line):

```json
{"pair_id": "p00001", "drug_a": "VOTUBIA", "drug_b": "TRAJENTA", "brand_a_id": "MKROW001094", "brand_b_id": "MKROW005141"}
```

**Output:**

```json
{"pair_id": "p00001", "severity": "moderate"}
```

**Metric:** macro-F1 over the four classes, computed on the private test part.
Every class counts equally, so the rare `minor` class matters as much as the
others.

```bash
.venv/bin/python -m scripts.evaluate_submission predictions.jsonl --labels <hidden labels>
```

**Submission:** a Docker image that reads the public files from `/data`
(read-only) and writes `/output/predictions.jsonl`. It runs with
`--network none`. See spec §7.1.

**Phases** (course rules):
- **Pure AI:** exactly one technology, e.g. GNN only.
- **Hybrid AI:** two or more technologies combined, e.g. knowledge graph + GNN,
  or GNN + gradient boosting.

**Scoring for other teams:** `max(0, min(1, (s − b)/(m − b)))`, where `b` is our
reference score. If nobody beats `b`, everyone gets 0 on our challenge. We chose
the strongest reference on validation (0.798), so the bar is high.

---

## 6. The data split (release v1)

Built by `make challenge-data` (`scripts/build_challenge_dataset.py`,
seed 20261212). The build fails if any leakage check fails.

| Class | Train | Test |
| --- | --- | --- |
| none_documented | 3,878 | 969 |
| moderate | 2,604 | 651 |
| major | 1,110 | 277 |
| minor | 164 | 41 |
| **Total** | **7,756** | **1,938** (581 public leaderboard / 1,357 private) |

How it was made:
- **Drugs and labels:**
  - 245 drugs (1,813 brands): single-ingredient, systemic, fully mapped.
  - Every drug is *listing-complete* in the DDInter download, so
    `none_documented` cannot be guessed from download coverage.
  - Labels come from DDInter 2.0. Pairs with `Unknown` severity are
    excluded.
  - `none_documented` is a 1:1 random sample of undocumented pairs.
- **Split:** by **ingredient pair**, stratified 80/20. All 245 drugs appear in
  training; every test drug has at least 3 training pairs. Only the pairs are
  new (transductive link prediction).
- **No validation set is provided.** Make your own from `train.csv`, e.g. a
  stratified 10% split or cross-validation.

Files in `data/challenge/v1/`:
- `public/`: `registry.csv`, `brand_to_drug.csv`, `drugs.csv`, `train.csv`,
  `test_input.jsonl`, `sample_submission.jsonl`, `catalog.jsonld`.
- `hidden/test_labels.csv`: organiser only.
- `manifest.json`: checksums and audit results.

---

## 7. Benchmark

**Reference = `b` = private macro-F1 0.7979** (95% CI 0.759–0.839): an
ensemble of our GraphSAGE and Stefan's R-GCN.

| Model | Validation (train-only) | Private macro-F1 | F1 none / minor / moderate / major |
| --- | --- | --- | --- |
| **Reference: GraphSAGE + R-GCN ensemble** (`scripts/ensemble_solution.py`, `Dockerfile.reference`) | **0.7645** | **0.7979** | 0.886 / 0.623 / 0.827 / 0.856 |
| R-GCN alone (Stefan's model; `scripts/rgcn_solution.py`, `Dockerfile.rgcn`) | 0.7494 | 0.7771 | 0.867 / 0.571 / 0.824 / 0.846 |
| GraphSAGE alone (`scripts/gnn_reference.py`) | 0.7233 | 0.7606 | 0.889 / 0.540 / 0.783 / 0.829 |
| Logistic regression, ATC + neighbour label profiles | — | 0.598 | 0.75 / 0.26 / 0.69 / 0.69 |
| Logistic regression, ATC only | — | 0.437 | 0.66 / 0.09 / 0.48 / 0.52 |
| Random (training class frequencies) | — | 0.253 | |
| Always `none_documented` | — | 0.167 | |
| Always `moderate` | — | 0.126 | |

**The reference** averages the class probabilities of two GNNs, each over 3
seeds:
- **GraphSAGE:** 2 layers, 64 hidden units; ATC prefixes plus training degree as
  features; untyped interaction edges.
- **R-GCN (Stefan):** severity-typed edges (major, moderate, minor) and ATC
  codes as graph nodes.

**How it was chosen:**
- **By validation only.** The three candidates were compared on the train-only
  validation split; the ensemble won before its test score was computed.
- **Fixed settings.** Neither member was tuned on test data.
- **Same ordering on test.** The order on test matches validation.

It runs offline in Docker in about 42 seconds:

```bash
docker build -f Dockerfile.reference -t wbs-severity-reference .
docker run --rm --network none -v "$PWD/data/challenge/v1/public:/data:ro" -v "$PWD/out:/output" wbs-severity-reference
```

**Not the benchmark:** the Codex pipeline's 0.79. It was measured on a
different split that contains the coverage shortcut
([review_codex_gnn_main.md](review_codex_gnn_main.md)), so the two scores are
not comparable.

---

## 8. Leakage rules (please read)

Checked for release v1 (`manifest.json` and `scripts/check_coverage_shortcut.py`):

- **No pair in both sets:** no test pair appears in training, even after
  mapping brands to ingredients.
- **No coverage shortcut:** predicting from download coverage alone scores
  0.167, the same as a constant guess.
- **No labels in public files:** the public package contains no test labels.
- **Reference never sees labels:** neither member reads the hidden labels to
  train or predict. In both, a training pair is never a message edge in the
  step where it is the target.

When you build a solution:
1. **Tune only on training data,** with your own validation split or CV. Never
   choose models, thresholds or epochs by test or leaderboard scores.
2. **No external interaction data** in your solution: no DDInter, DrugBank,
   drugs.com, label texts or LLM-generated interaction lists. The test labels
   come from public DDInter, so using it would be cheating. The offline Docker
   run enforces part of this; code is reviewed.
3. **Allowed extra data:** OnSIDES side-effect profiles (CC BY 4.0) and the FDA
   CYP/transporter tables (public domain).
4. **Watch for coverage artifacts:** if you build your own split, run
   `scripts/check_coverage_shortcut.py`. Restrict pairs to listing-complete
   drugs, or `none_documented` becomes predictable from coverage alone.
5. **Don't train on the explorer's side-effect signal or source evidence.** The
   risk model (`interaction_risk.sqlite`) was trained on *all* DDInter pairs,
   including our test pairs.

**Known small issue (open):** the published `catalog.jsonld` contains the
SHA-256 checksum of the hidden labels file. It reveals no label, but it would
let someone confirm a fully guessed labelling. It should be removed and the
package re-published.

---

## 9. Ideas to beat the reference (for our solutions)

**Already in the reference:** Stefan's R-GCN (severity-typed edges, ATC nodes) and ensembling
it with GraphSAGE. A team solution must now beat 0.798. See
[rgcn_solution.md](rgcn_solution.md), including the training bug fixed while packaging it.

1. **Improve `minor` (F1 0.62 in the reference).** Use class weights,
   thresholds or a focal loss tuned with CV.
2. **Go further with edge severity.** Try per-relation decoders, attention over
   relations (e.g. RGAT) or more layers.
3. **Add the allowed features.** Use OnSIDES side-effect overlap (bleeding,
   QT, serotonin, liver) and FDA enzyme roles (inhibitor + substrate).
4. **Try gradient boosting with graph features:** common neighbours, label
   profiles, ATC overlap, degree. This counts as Hybrid if combined with a GNN.
5. **Ensemble** models and seeds, with hyperparameters chosen by CV.

---

## 10. Status against the course rules

| Requirement (Правилник §2.2–2.4) | Status |
| --- | --- |
| Task, formats, solved example | ✅ spec §1, §6 |
| Preferred technology and justification | ✅ GNN |
| Public training data | ✅ GitHub release + Drive |
| Non-public test data | ✅ kept by the organiser |
| DCAT-AP metadata | ⚠️ `catalog.jsonld` generated. Contact e-mail and the registry licence are still open. |
| Metric and procedure | ✅ macro-F1 + evaluator |
| Simple reference with the preferred technology | ✅ GNN ensemble (GraphSAGE + R-GCN) 0.7979 |
| Pure/Hybrid phases, Docker submission | ✅ spec §7 |

Step-by-step submission: [SUBMISSION.md](SUBMISSION.md).

Open items:
1. **Registry licence:** confirm with MALMED / the Ministry of Health.
2. **DCAT-AP details:** add a contact e-mail and the public spec URL.
3. **Catalogue fix:** remove the hidden-label checksum and re-publish.
4. **Course submission:** submit the challenge through the course process.

---

## 11. Key commands

```bash
make test                 # all Python tests
make graph                # rebuild knowledge graph + validation
make serve                # explorer + GNN page (8765)
make gnn-ui               # Codex GNN app (8766)
make challenge-data       # rebuild release v1 (organiser; needs DDInter data)
make challenge-baselines  # score baselines
make challenge-reference  # train/score the reference ensemble (needs PyTorch)
make challenge-gnn        # GraphSAGE member alone
make challenge-rgcn       # R-GCN member alone
.venv/bin/python -m scripts.build_dcat_catalog --version v1        # DCAT-AP metadata
.venv/bin/python -m scripts.package_public_release --version v1    # public ZIP
```
