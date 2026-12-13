# Relational GNN (R-GCN), member of the challenge reference

**Model by Stefan Velkov** (branch `stefan`, `scripts/train/`). Packaged for challenge release v1
as `scripts/rgcn_solution.py` with a Docker image, `Dockerfile.rgcn`.

Since 2026-12-13 the challenge reference is the **ensemble of this R-GCN and the GraphSAGE**
(`scripts/ensemble_solution.py`, `b` = 0.7979; spec §8). The ensemble was chosen because it had
the best train-only validation score: ensemble 0.7645, R-GCN 0.7494, GraphSAGE 0.7233. This
document describes the R-GCN member.

## Result on release v1

| Model | Private macro-F1 (95% CI) | Public | none / minor / moderate / major |
| --- | --- | --- | --- |
| **Reference: ensemble of both** | **0.7979** (0.759–0.839) | 0.7968 | 0.886 / 0.623 / 0.827 / 0.856 |
| R-GCN alone | 0.7771 (0.741–0.818) | 0.8257 | 0.867 / 0.571 / 0.824 / 0.846 |
| GraphSAGE alone | 0.7606 (0.727–0.801) | 0.7667 | 0.889 / 0.540 / 0.783 / 0.829 |

- **Setup:** 3 seeds (11, 22, 33), probabilities averaged.
- **Run:** about 25 s on one CPU core, deterministic. The Docker run with `--network none` gives
  byte-identical predictions.
- **The gain is real but small.** The confidence intervals overlap. Before packaging, 12 single-seed
  runs scored 0.746–0.808, with a mean of 0.780 for this configuration with the bug fix. Seed
  averaging is what makes it stable.

## Why it beats the GraphSAGE alone

1. **Severity-typed edges.** Major, moderate and minor interactions are separate relations with their
   own weights. A drug's embedding encodes *how* it interacts with its neighbours, not only *that* it
   does. The GraphSAGE uses one untyped edge kind.
2. **ATC codes as graph nodes.** ATC levels 1–3 are nodes with learned embeddings. A drug starts as
   the mean of its ATC ancestors, and drugs in the same class exchange messages even without a
   recorded interaction. The GraphSAGE uses fixed multi-hot ATC features instead.
3. **A richer symmetric decoder,** `[h_a + h_b, h_a·h_b, |h_a − h_b|]` → 64 → 32 → 4, and 5 optimiser
   steps per epoch.

## What changed from the `stefan` branch

| Change | Why |
| --- | --- |
| 4 classes (`none_documented` added). These pairs are training targets only, never message edges. | The challenge task has 4 classes; the branch has 3. |
| **Bug fix.** In every step, the supervision pairs are really removed from message passing. | On the branch, `build_graph_data` also stored every training interaction edge, so the excluded pairs came back in. A target could see its own label edge. This didn't leak test labels, but the model trained on a shortcut that isn't there at test time. |
| Reads only the public files. ATC level 3 = the most frequent code among a drug's registry brands (his rule). Atezolizumab, which has no ATC, gets a placeholder `Z/Z00/Z00Z`. | Solutions must run on the public release only; the branch read the full database. |
| Plain PyTorch R-GCN layer | No PyTorch Geometric dependency. It is numerically identical to `RGCNConv` (mean aggregation, root weight, 8 bases), verified to 1e-6. |
| His **default** hyperparameters, 3 seeds averaged | His tuned settings were searched on a split of the full database, which contains our hidden test pairs. |
| No committed checkpoints or images | The branch commits 278 MB of outputs; generated files stay out of Git. |

## Run it

```bash
make challenge-rgcn          # train, write data/challenge/v1/solutions/rgcn.jsonl, score (organiser only)

docker build -f Dockerfile.rgcn -t wbs-severity-rgcn .
docker run --rm --network none --cpus 1 --memory 2g \
  -v "$PWD/data/challenge/v1/public:/data:ro" -v "$PWD/out:/output" wbs-severity-rgcn
```

Scoring reads `hidden/test_labels.csv` only when it exists (organiser side), and only after the
predictions are written. Nothing in the model uses it.

## Next ideas

- **Improve `minor` (0.57).** Tune class weights or a decision threshold with CV on `train.csv`.
- **Add the allowed features.** OnSIDES side-effect overlap and FDA CYP roles, as extra node
  features. This counts as Hybrid AI.
