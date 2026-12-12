# DDI Severity Prediction GNN Training

PyTorch Geometric pipeline to predict drug-drug interaction severity (Major/Moderate/Minor) from the medication knowledge graph.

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
```

## Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--db` | required | Path to `medication_kg.sqlite` |
| `--max-atc-level` | 3 | ATC hierarchy depth (1, 2, or 3) |
| `--mp-edges` | `hierarchy+interaction` | Message passing edges: `hierarchy` or `hierarchy+interaction` |
| `--split` | `random` | Split strategy: `random` or `cold_start` |
| `--run-both-mp` | False | Run both MP variants and compare |
| `--hidden-dim` | 64 | GNN hidden dimension |
| `--n-layers` | 2 | Number of GNN layers |
| `--epochs` | 200 | Max training epochs |
| `--patience` | 20 | Early stopping patience |
| `--supervision-ratio` | 0.2 | Fraction of train pairs used as supervision per step |
| `--use-substance-id-embedding` | False | Add learnable substance ID embeddings |

## Outputs (in `scripts/train/outputs/`)

- `split.csv` - Train/val/test split with pair IDs and severity
- `metrics.json` - All results (baselines, both MP variants)
- `best_model.pt` - Best model checkpoint
- `training_curves_*.png` - Loss and validation F1 curves
- `confusion_matrix_*.png` - Test set confusion matrix

## Graph Construction

- **Nodes**: ATC codes (levels 1–3) + DDInter substances
- **Hierarchy edges**: Substance → ATC-L3 → ATC-L2 → ATC-L1 (bidirectional)
- **Interaction edges**: Substance–Substance per severity (Major/Moderate/Minor), only from TRAIN
- **Node features**: ATC nodes = learnable embeddings; Substance = mean of ancestor ATC embeddings
- **Label leakage prevention**: Each step, 20% of train pairs are supervision targets; those exact pairs are excluded from MP edges for that step

## Baselines (computed on same split)

1. **Majority class** - Always predicts most frequent severity in training
2. **ATC backoff** - For test pair, looks up most common severity among train pairs with same ATC-L3 pair; backs off to L2, L1, then global majority

## Expected Sanity Numbers

- ~12,500 labeled pairs (both substances have ATC)
- ~459 substances with ATC codes
- Severity: ~9,100 Moderate, ~2,600 Major, ~760 Minor

If actual numbers differ significantly, the script warns but continues.