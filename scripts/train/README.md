# DDI Severity Prediction GNN Training
 
PyTorch Geometric pipeline to predict drug-drug interaction severity (Major/Moderate/Minor) from the medication knowledge graph.
It can run a single train/val/test experiment or a K-fold cross-validation search for the best hyper-parameters.
 
## Quick Start
 
```bash
# Install dependencies
pip install -r scripts/train/requirements.txt
 
# Train with default settings (ATC level 3, hierarchy + interaction edges)
python scripts/train/train.py --db data/intermediate/medication_kg.sqlite
 
# Train with only hierarchy edges (ablation)
python scripts/train/train.py --db data/intermediate/medication_kg.sqlite --mp-edges hierarchy
 
# Run both variants for comparison
python scripts/train/train.py --db data/intermediate/medication_kg.sqlite --run-both-mp
 
# Cold-start split (hold out 15% of substances)
python scripts/train/train.py --db data/intermediate/medication_kg.sqlite --split cold_start
 
# Cross-validation hyper-parameter search (default grid, 5 folds)
python scripts/train/train.py --db data/intermediate/medication_kg.sqlite --cv --epochs 100 --patience 15 --min-epochs 20
 
# Cross-validation with a custom grid, both message-passing variants, named run (can be resumed)
python scripts/train/train.py --db data/intermediate/medication_kg.sqlite --cv --run-both-mp \
    --grid lr=1e-3,5e-3 --grid hidden_dim=32,64 --grid dropout=0.3,0.5 --cv-name search_1
```
 
On Windows PowerShell write the command on one line (or end each line with a backtick `` ` `` instead of `\`).
 
## Key Arguments
 
| Argument | Default | Description |
|----------|---------|-------------|
| `--db` | required | Path to `medication_kg.sqlite` |
| `--output-dir` | `scripts/train/outputs` | Where everything is saved |
| `--max-atc-level` | 3 | ATC hierarchy depth (1, 2, or 3) |
| `--mp-edges` | `hierarchy+interaction` | Message passing edges: `hierarchy` or `hierarchy+interaction` |
| `--run-both-mp` | False | Run both MP variants and compare |
| `--split` | `random` | Split strategy: `random` or `cold_start` |
| `--cold-start-frac` | 0.15 | Fraction of substances held out for the cold-start test set |
| `--seed` | 42 | Random seed |
| `--hidden-dim` | 64 | GNN hidden dimension |
| `--n-layers` | 2 | Number of GNN layers |
| `--dropout` | 0.3 | Dropout rate |
| `--lr` | 0.005 | Learning rate |
| `--weight-decay` | 0.0001 | Adam weight decay |
| `--epochs` | 200 | Max training epochs |
| `--patience` | 30 | Early stopping patience (epochs without improvement) |
| `--min-epochs` | 30 | Early stopping is disabled before this epoch |
| `--supervision-ratio` | 0.2 | Fraction of train pairs used as targets per step. `1/ratio` optimizer steps per epoch (5 by default) |
| `--use-substance-id-embedding` | False | Add learnable substance ID embeddings |
 
## Cross-Validation Arguments
 
| Argument | Default | Description |
|----------|---------|-------------|
| `--cv` | False | Run the K-fold CV hyper-parameter search instead of a single run |
| `--cv-folds` | 5 | Number of folds |
| `--grid NAME=V1,V2` | see below | Search space. Repeat the flag once per hyper-parameter. Allowed names: `lr`, `weight_decay`, `dropout`, `hidden_dim`, `n_layers`, `supervision_ratio` |
| `--max-trials` | all | Evaluate only a reproducible random subset of N configurations from the grid |
| `--cv-name` | timestamp | Name of the run folder under `outputs/cv/`. **Re-using a name resumes an interrupted search** (finished folds are skipped) |
| `--cv-no-plots` | False | Do not save per-fold images (saves time and disk) |
| `--cv-verbose` | False | Print every epoch of every CV run (otherwise one line per fold) |
 
Default grid when no `--grid` is given: `lr = 1e-3, 5e-3`, `hidden_dim = 32, 64`, `dropout = 0.3, 0.5`, `weight_decay = 1e-4, 1e-3` (16 configurations).
 
## How the Cross-Validation Works
 
1. The 20% **test set is never used during the search.**
2. The remaining 80% (train + val) is the *development set*. It is cut into K folds:
   - `--split random`: stratified K-fold over pairs (every fold keeps the Major/Moderate/Minor proportions).
   - `--split cold_start`: the substances are divided into K groups. The held-out part of a fold is every pair that touches a held-out substance, and the training part contains none of those substances. Note that this uses fewer training pairs per fold (with 5 folds roughly 64% of the development set).
3. For every configuration and every fold:
   - the held-out fold is the score set,
   - the other folds are split 90/10 into train and an **inner validation set used only for early stopping**,
   - the best checkpoint (by inner validation macro-F1) is evaluated once on the held-out fold.
4. Configurations are ranked by **mean held-out macro-F1** over the folds (ties are broken by the lower standard deviation).
5. The best configuration is retrained once on the whole development set and evaluated **once** on the test set (`final_best/`), next to the baselines.
 
Leakage guards: an assertion checks that no held-out pair is present in the train or inner validation set, and inside training the target pairs are never message-passing edges in their own step.
 
The CV estimate (mean ± std over folds) is the number to use for choosing hyper-parameters. The test score of `final_best` is the number to report. If the two differ a lot, something is wrong or the search overfit the folds.
 
**How long does it take?** Training runs = configurations x folds (default grid: 16 x 5 = 80 per MP variant, doubled with `--run-both-mp`). First time one normal run to see the seconds per epoch, then plan. To keep it manageable use `--max-trials 8`, `--epochs 100 --patience 15 --min-epochs 20` and `--cv-no-plots`.
 
## Outputs
 
### Single run (in `scripts/train/outputs/`)
 
- `split.csv` - Train/val/test split with pair IDs and severity
- `metrics.json` - All results (baselines, MP variants)
- `best_model_<variant>.pt` - Best model checkpoint per variant (`hierarchy_interaction`, `hierarchy`)
- `training_curves_<variant>.png` - Loss, F1 and accuracy curves
- `confusion_matrix_<variant>.png` - Test set confusion matrix
 
### Cross-validation (in `scripts/train/outputs/cv/<cv-name>/`)
 
Every configuration has its own folder and every fold its own sub-folder, so nothing is overwritten.
 
```text
cv/<cv-name>/
├── cv_overall.json                       # best params + test score per MP variant
└── <variant>/                            # hierarchy_interaction/ and/or hierarchy/
    ├── cv_config.json                    # grid, folds, args
    ├── fold_assignments.csv              # which pairs were held out in which fold
    ├── cv_results.csv                    # all configurations, sorted by mean macro-F1
    ├── best_config.json                  # the winning hyper-parameters
    ├── trial_001_dropout0.3_hd32_lr0.001_wd0.0001/
    │   ├── config.json                   # this configuration
    │   ├── summary.json                  # mean/std over folds, per-class means
    │   ├── fold_1/
    │   │   ├── metrics.json              # fold score, per-class F1, best epoch, full history
    │   │   ├── best_model_<variant>.pt
    │   │   ├── training_curves_<variant>.png
    │   │   └── confusion_matrix_<variant>.png
    │   ├── fold_2/ ...
    │   └── fold_5/
    ├── trial_002_.../
    └── final_best/                       # best config retrained on the dev set, scored once on the test set
        ├── metrics.json                  # includes CV estimate, test scores and baselines
        └── best_model_<variant>.pt, *.png
```
 
Folder names encode the values: `lr` learning rate, `hd` hidden dim, `do` dropout, `wd` weight decay, `nl` layers, `sr` supervision ratio.
 
## Graph Construction
 
- **Nodes**: ATC codes (levels 1–3) + DDInter substances
- **Hierarchy edges**: Substance → ATC-L3 → ATC-L2 → ATC-L1 (bidirectional)
- **Interaction edges**: Substance–Substance per severity (Major/Moderate/Minor), only from TRAIN
- **Node features**: ATC nodes = learnable embeddings; Substance = mean of ancestor ATC embeddings
- **Label leakage prevention**: Each epoch the training pairs are cut into folds (`1/supervision-ratio`, 5 by default). In every optimizer step one fold is the supervision target and all other training pairs are the message-passing edges, so a target pair is never an edge in its own step and every training pair is a target once per epoch.
 
## Baselines (computed on same split)
 
1. **Majority class** - Always predicts most frequent severity in training
2. **ATC backoff** - For test pair, looks up most common severity among train pairs with same ATC-L3 pair; backs off to L2, L1, then global majority
 
In cross-validation mode the baselines for `final_best` are fitted on the whole development set (train + val) and scored on the test set.
 
## Expected Sanity Numbers
 
- ~12,500 labeled pairs (both substances have ATC)
- ~459 substances with ATC codes
- Severity: ~9,100 Moderate, ~2,600 Major, ~760 Minor
 
If actual numbers differ significantly, the script warns but continues.
 