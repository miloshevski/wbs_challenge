#!/usr/bin/env python
"""Training script for DDI severity prediction GNN (with optional cross-validation search).

Usage:
    # single run (train/val/test split)
    python scripts/train/train.py --db data/intermediate/medication_kg.sqlite --max-atc-level 3
    python scripts/train/train.py --db data/intermediate/medication_kg.sqlite --run-both-mp
    python scripts/train/train.py --db data/intermediate/medication_kg.sqlite --split cold_start

    # hyper-parameter search with K-fold cross-validation
    python scripts/train/train.py --db data/intermediate/medication_kg.sqlite --cv --epochs 100 --patience 15
    python scripts/train/train.py --db ... --cv --grid lr=1e-3,5e-3 --grid hidden_dim=32,64 --max-trials 8
    python scripts/train/train.py --db ... --cv --run-both-mp --cv-name my_search   # re-run with the same name = resume

How the cross-validation works (see README.md for details):
  * The 20% TEST set is never touched during the search.
  * The remaining 80% (train + val) is the development set. It is cut into K folds
    (stratified by severity for --split random; by held-out substances for --split cold_start).
  * For every hyper-parameter configuration and every fold: the fold is the held-out score set,
    the rest is split 90/10 into train and an inner validation set that is used ONLY for early stopping.
  * The configuration with the best mean held-out macro-F1 is retrained once on the development set
    and evaluated once on the test set (folder `final_best`).
  * Every configuration gets its own folder and every fold its own sub-folder (metrics, curves,
    confusion matrix, checkpoint).
"""

import argparse
import datetime
import itertools
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
import matplotlib

matplotlib.use("Agg")  # no display needed (works over SSH / in scripts)
import matplotlib.pyplot as plt
import seaborn as sns

from data import (
    load_db, get_substance_atc_mapping, get_labeled_pairs,
    build_graph_data, create_split, save_split, load_split,  # noqa: F401
    verify_split, compute_class_weights, majority_baseline, atc_backoff_baseline
)
from model import DDIGNN, DDIGraphData

CLASS_NAMES = ["Major", "Moderate", "Minor"]
CLASS_LABELS = [0, 1, 2]

# Hyper-parameters that can appear in --grid, with their types and short folder-name tags.
GRID_TYPES = {"lr": float, "weight_decay": float, "dropout": float, "supervision_ratio": float,
              "hidden_dim": int, "n_layers": int}
GRID_SHORT = {"lr": "lr", "weight_decay": "wd", "dropout": "do", "supervision_ratio": "sr",
              "hidden_dim": "hd", "n_layers": "nl"}
DEFAULT_GRID = {"lr": [1e-3, 5e-3], "hidden_dim": [32, 64],
                "dropout": [0.3, 0.5], "weight_decay": [1e-4, 1e-3]}


# --------------------------------------------------------------------------- utils
def set_seed(seed: int = 42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def args_to_dict(args) -> Dict:
    """JSON/checkpoint friendly copy of the CLI args. Does NOT modify `args`."""
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def pairs_to_arrays(df: pd.DataFrame, graph_data: Dict):
    """DataFrame of pairs -> three numpy arrays (substance idx a, substance idx b, label)."""
    s2i = graph_data["substance_to_idx"]
    a = np.fromiter((s2i[x] for x in df["a"]), dtype=np.int64, count=len(df))
    b = np.fromiter((s2i[x] for x in df["b"]), dtype=np.int64, count=len(df))
    y = df["severity_idx"].to_numpy(dtype=np.int64)
    return a, b, y


def pair_keys(df: pd.DataFrame) -> set:
    """Unordered pair keys, so (a, b) and (b, a) count as the same pair."""
    return {tuple(sorted(p)) for p in zip(df["a"], df["b"])}


def build_mp_graph(graph_builder, graph_data, a, b, y, device):
    """Build message-passing edges from the given pairs.

    The two original call sites unpacked build_pyg_data() differently (5 values in the
    training step, 4 values in evaluate), so they cannot both have been correct.
    This helper accepts either layout. Once you know the real return value of
    DDIGraphData.build_pyg_data, replace this with a plain unpack.
    """
    pairs = list(zip(a.tolist(), b.tolist(), y.tolist()))
    out = graph_builder.build_pyg_data(graph_data, pairs, device)
    if len(out) == 5:      # x, edge_index, edge_type, pair_indices, labels
        return out[1], out[2]
    if len(out) == 4:      # edge_index, edge_type, pair_indices, labels
        return out[0], out[1]
    raise ValueError(f"build_pyg_data returned {len(out)} values, expected 4 or 5")


def forward_pairs(model, graph_data, edge_index, edge_type, a, b):
    """Run the model for the given (a, b) substance index pairs."""
    pair_list = list(zip(a.tolist(), b.tolist()))
    return model(
        edge_index, edge_type, pair_list,
        graph_data["substance_to_ancestors"],
        graph_data["atc_to_idx"],
        graph_data["substance_to_idx"],
    )


def build_model(args, graph_data, mp_edge_types, device):
    return DDIGNN(
        n_atc=graph_data["n_atc"],
        n_substances=graph_data["n_substances"],
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
        n_relations=len(mp_edge_types),
        use_substance_id_embedding=args.use_substance_id_embedding,
    ).to(device)


# --------------------------------------------------------------------------- data
def prepare_data(
    db_path: Path,
    max_atc_level: int = 3,
    split_type: str = "random",
    split_seed: int = 42,
    cold_start_frac: float = 0.15,
    use_substance_id_embedding: bool = False,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """Load data, create splits, build graph structure."""
    print(f"Loading database from {db_path}...")
    conn = load_db(db_path)

    print("Mapping substances to ATC codes...")
    substance_atc = get_substance_atc_mapping(conn, max_atc_level)
    print(f"  Substances with ATC: {len(substance_atc)}")

    print("Loading labeled interaction pairs...")
    pairs_df = get_labeled_pairs(conn, substance_atc)
    print(f"  Labeled pairs (both substances have ATC): {len(pairs_df)}")
    print(f"  Severity distribution: {pairs_df['severity'].value_counts().to_dict()}")

    # Sanity checks (expected: ~12.5k pairs, ~459 substances)
    n_pairs = len(pairs_df)
    n_substances = len(substance_atc)
    print("\nSanity check:")
    print(f"  Pairs: {n_pairs} (expected ~12500)")
    print(f"  Substances: {n_substances} (expected ~459)")
    if n_pairs < 10000 or n_pairs > 15000:
        print(f"  WARNING: Pair count {n_pairs} differs significantly from expected!")
    if n_substances < 400 or n_substances > 550:
        print(f"  WARNING: Substance count {n_substances} differs significantly from expected!")

    print(f"\nCreating {split_type} split (seed={split_seed})...")
    train_df, val_df, test_df = create_split(
        pairs_df, test_size=0.2, val_size=0.1, seed=split_seed,
        cold_start=(split_type == "cold_start"), cold_start_frac=cold_start_frac,
    )
    print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"  Train severity dist: {train_df['severity'].value_counts().to_dict()}")
    print(f"  Val severity dist: {val_df['severity'].value_counts().to_dict()}")
    print(f"  Test severity dist: {test_df['severity'].value_counts().to_dict()}")
    verify_split(train_df, val_df, test_df)

    print("\nBuilding graph structure...")
    graph_data = build_graph_data(
        conn, substance_atc, train_df,
        max_atc_level=max_atc_level,
        use_substance_id_embedding=use_substance_id_embedding,
        mp_edges="hierarchy+interaction",  # which edge types are really used is set by mp_edge_types
    )
    print(f"  ATC nodes: {graph_data['n_atc']}")
    print(f"  Substance nodes: {graph_data['n_substances']}")

    conn.close()
    return graph_data, train_df, val_df, test_df, substance_atc


def build_mp_edge_types(max_atc_level: int, use_interaction_edges: bool):
    """Build list of relation types for message passing."""
    edge_types = []
    for level in range(1, max_atc_level + 1):
        edge_types.append(f"substance_to_atc_L{level}")
        edge_types.append(f"substance_to_atc_L{level}_rev")
    if use_interaction_edges:
        for sev in range(3):
            edge_types.append(f"interaction_sev{sev}")
    return edge_types


# --------------------------------------------------------------------------- train / eval
def train_epoch(model, graph_builder, graph_data, train_arr, device, optimizer,
                class_weights, n_folds, rng):
    """One epoch = n_folds optimizer steps; every training pair is a target exactly once.

    For each fold: the fold is the supervision target, all remaining training pairs
    are the message-passing edges. A target pair is therefore never an edge in its own step.
    """
    model.train()
    a, b, y = train_arr
    n = len(y)
    perm = rng.permutation(n)
    weights = class_weights.to(device)

    losses, all_pred, all_true = [], [], []
    for fold in np.array_split(perm, n_folds):
        keep = np.ones(n, dtype=bool)
        keep[fold] = False
        edge_index, edge_type = build_mp_graph(
            graph_builder, graph_data, a[keep], b[keep], y[keep], device)

        logits = forward_pairs(model, graph_data, edge_index, edge_type, a[fold], b[fold])
        target = torch.from_numpy(y[fold]).to(device)
        loss = F.cross_entropy(logits, target, weight=weights)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        losses.append(loss.item())
        all_pred.append(logits.argmax(dim=1).detach().cpu().numpy())
        all_true.append(y[fold])

    preds = np.concatenate(all_pred)
    true = np.concatenate(all_true)
    return float(np.mean(losses)), {
        "train_acc": accuracy_score(true, preds),
        "train_macro_f1": f1_score(true, preds, average="macro", labels=CLASS_LABELS, zero_division=0),
    }


@torch.no_grad()
def evaluate(model, graph_data, eval_df, edge_index, edge_type, device) -> Dict:
    """Evaluate on val/test. `edge_index/edge_type` are built from ALL training pairs once
    (no leakage: eval pairs are never training pairs)."""
    model.eval()
    a, b, y = pairs_to_arrays(eval_df, graph_data)
    logits = forward_pairs(model, graph_data, edge_index, edge_type, a, b)
    preds = logits.argmax(dim=1).cpu().numpy()
    return {
        "accuracy": accuracy_score(y, preds),
        "macro_f1": f1_score(y, preds, average="macro", labels=CLASS_LABELS, zero_division=0),
        "per_class_f1": f1_score(y, preds, average=None, labels=CLASS_LABELS, zero_division=0).tolist(),
        "predictions": preds,
        "true_labels": y,
        "logits": logits.cpu().numpy(),
    }


def train(model, graph_builder, graph_data, train_df, val_df, test_df, device, args, tag: str,
          verbose: bool = True) -> Dict:
    """Full training loop with early stopping on `val_df`; final scores are on `test_df`.

    (In cross-validation `test_df` is the held-out fold.)
    """
    log = print if verbose else (lambda *a, **k: None)

    class_weights = compute_class_weights(train_df["severity_idx"].tolist())
    log(f"Class weights: {class_weights}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_arr = pairs_to_arrays(train_df, graph_data)
    # Edges from ALL training pairs, used for validation and test (built once).
    full_edge_index, full_edge_type = build_mp_graph(graph_builder, graph_data, *train_arr, device)

    n_folds = max(2, int(round(1.0 / args.supervision_ratio)))
    log(f"Optimizer steps per epoch: {n_folds}")
    rng = np.random.default_rng(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"best_model_{tag}.pt"

    best_val_f1, best_epoch, patience_counter = -1.0, 0, 0
    history = {"train_loss": [], "train_f1": [], "val_f1": [], "val_acc": []}

    for epoch in range(1, args.epochs + 1):
        loss, tm = train_epoch(model, graph_builder, graph_data, train_arr, device,
                               optimizer, class_weights, n_folds, rng)
        val = evaluate(model, graph_data, val_df, full_edge_index, full_edge_type, device)

        history["train_loss"].append(loss)
        history["train_f1"].append(tm["train_macro_f1"])
        history["val_f1"].append(val["macro_f1"])
        history["val_acc"].append(val["accuracy"])

        log(f"Epoch {epoch:3d} | Loss: {loss:.4f} | Train F1: {tm['train_macro_f1']:.4f} | "
            f"Val F1: {val['macro_f1']:.4f} | Val Acc: {val['accuracy']:.4f}")

        if val["macro_f1"] > best_val_f1 + 1e-6:
            best_val_f1, best_epoch, patience_counter = val["macro_f1"], epoch, 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_f1": best_val_f1,
                "args": args_to_dict(args),
            }, ckpt_path)
            log(f"  -> New best model saved (Val F1: {best_val_f1:.4f})")
        else:
            patience_counter += 1
            # early stopping is only allowed after the warm-up period
            if epoch >= args.min_epochs and patience_counter >= args.patience:
                log(f"Early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test = evaluate(model, graph_data, test_df, full_edge_index, full_edge_type, device)

    return {"best_epoch": best_epoch, "best_val_f1": best_val_f1,
            "test_metrics": test, "history": history}


# --------------------------------------------------------------------------- reporting
def plot_results(history: Dict, test_metrics: Dict, output_dir: Path, tag: str):
    """Save the training curves and the confusion matrix as two separate images."""
    output_dir = Path(output_dir)

    fig, ax = plt.subplots(figsize=(7, 5))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="Train loss")
    ax.plot(epochs, history["train_f1"], label="Train macro-F1")
    ax.plot(epochs, history["val_f1"], label="Val macro-F1")
    ax.plot(epochs, history["val_acc"], label="Val accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.set_title(f"Training curves ({tag})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / f"training_curves_{tag}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    cm = confusion_matrix(test_metrics["true_labels"], test_metrics["predictions"], labels=CLASS_LABELS)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Test confusion matrix ({tag})")
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_{tag}.png", dpi=150)
    plt.close(fig)


def run_baselines(train_df, test_df, substance_atc, max_atc_level) -> Dict:
    """Run majority and ATC backoff baselines on the same split."""
    print("\nRunning baselines...")
    out = {}
    y = test_df["severity_idx"]

    maj = majority_baseline(train_df, test_df)
    out["majority"] = {
        "accuracy": accuracy_score(y, maj),
        "macro_f1": f1_score(y, maj, average="macro", labels=CLASS_LABELS, zero_division=0),
        "per_class_f1": f1_score(y, maj, average=None, labels=CLASS_LABELS, zero_division=0).tolist(),
    }
    atc = atc_backoff_baseline(train_df, test_df, substance_atc, max_atc_level)
    out["atc_backoff"] = {
        "accuracy": accuracy_score(y, atc),
        "macro_f1": f1_score(y, atc, average="macro", labels=CLASS_LABELS, zero_division=0),
        "per_class_f1": f1_score(y, atc, average=None, labels=CLASS_LABELS, zero_division=0).tolist(),
    }
    for name, r in out.items():
        print(f"  {name:<14} Acc={r['accuracy']:.4f}, Macro-F1={r['macro_f1']:.4f}, "
              f"Per-class F1={np.round(r['per_class_f1'], 3)}")
    return out


# --------------------------------------------------------------------------- cross-validation
def parse_grid(entries: List[str]) -> Dict[str, list]:
    """['lr=1e-3,5e-3', 'hidden_dim=32,64'] -> {'lr': [0.001, 0.005], 'hidden_dim': [32, 64]}"""
    if not entries:
        return {k: list(v) for k, v in DEFAULT_GRID.items()}
    grid = {}
    for entry in entries:
        key, sep, values = entry.partition("=")
        key = key.strip().replace("-", "_")
        if not sep or key not in GRID_TYPES:
            raise SystemExit(f"Bad --grid entry '{entry}'. Use name=v1,v2 with name in {sorted(GRID_TYPES)}")
        parsed = [GRID_TYPES[key](v) for v in values.split(",") if v.strip()]
        if not parsed:
            raise SystemExit(f"--grid {key} has no values")
        grid[key] = parsed
    return grid


def expand_grid(grid: Dict[str, list], max_trials, seed: int) -> List[Dict]:
    """All combinations; with --max-trials a reproducible random subset of them."""
    keys = sorted(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
    if max_trials and max_trials < len(combos):
        picked = sorted(random.Random(seed).sample(range(len(combos)), max_trials))
        combos = [combos[i] for i in picked]
    return combos


def trial_name(index: int, params: Dict) -> str:
    return f"trial_{index:03d}_" + "_".join(f"{GRID_SHORT[k]}{params[k]:g}" for k in sorted(params))


def make_cv_folds(dev_df: pd.DataFrame, n_folds: int, seed: int, cold_start: bool):
    """Return a list of (train_part, heldout_part) DataFrames.

    random:      stratified K-fold over pairs.
    cold_start:  substances are split into K groups; the held-out part of a fold is every pair
                 that touches a held-out substance, the train part contains none of them.
    """
    dev_df = dev_df.reset_index(drop=True)
    folds = []
    if cold_start:
        subs = np.array(sorted(set(dev_df["a"]) | set(dev_df["b"])))
        np.random.default_rng(seed).shuffle(subs)
        for group in np.array_split(subs, n_folds):
            g = set(group.tolist())
            touches = dev_df["a"].isin(g) | dev_df["b"].isin(g)
            folds.append((dev_df[~touches].reset_index(drop=True), dev_df[touches].reset_index(drop=True)))
    else:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for tr_idx, te_idx in skf.split(dev_df, dev_df["severity_idx"]):
            folds.append((dev_df.iloc[tr_idx].reset_index(drop=True),
                          dev_df.iloc[te_idx].reset_index(drop=True)))
    return folds


def inner_split(train_part: pd.DataFrame, seed: int, val_frac: float = 0.1):
    """Carve an inner validation set (used only for early stopping) out of the training part."""
    tr, va = train_test_split(train_part, test_size=val_frac,
                              stratify=train_part["severity_idx"], random_state=seed)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def summarize_folds(records: List[Dict]) -> Dict:
    f1 = np.array([r["heldout_macro_f1"] for r in records])
    acc = np.array([r["heldout_accuracy"] for r in records])
    per = np.array([r["heldout_per_class_f1"] for r in records])
    ddof = 1 if len(records) > 1 else 0
    return {
        "n_folds_done": len(records),
        "mean_macro_f1": float(f1.mean()), "std_macro_f1": float(f1.std(ddof=ddof)),
        "mean_accuracy": float(acc.mean()),
        "mean_f1_major": float(per[:, 0].mean()),
        "mean_f1_moderate": float(per[:, 1].mean()),
        "mean_f1_minor": float(per[:, 2].mean()),
        "mean_best_epoch": float(np.mean([r["best_epoch"] for r in records])),
        "fold_macro_f1": [float(x) for x in f1],
    }


def run_cv_for_variant(args, graph_data, train_df, val_df, test_df, substance_atc, device, mp_variant):
    """Grid/random search with K-fold CV for one message-passing variant."""
    tag = mp_variant.replace("+", "_")
    cold = args.split == "cold_start"
    cv_root = Path(args.output_dir) / "cv" / args.cv_name / tag
    cv_root.mkdir(parents=True, exist_ok=True)

    dev_df = pd.concat([train_df, val_df], ignore_index=True)   # test_df stays untouched
    folds = make_cv_folds(dev_df, args.cv_folds, args.seed, cold)
    grid = parse_grid(args.grid)
    combos = expand_grid(grid, args.max_trials, args.seed)

    print(f"\n{'=' * 70}\nCross-validation | mp-edges={mp_variant} | split={args.split}\n{'=' * 70}")
    print(f"Dev set: {len(dev_df)} pairs, {args.cv_folds} folds, {len(combos)} configurations, "
          f"{len(combos) * args.cv_folds} training runs")
    print(f"Output folder: {cv_root}")

    write_json(cv_root / "cv_config.json", {
        "grid": grid, "n_configs": len(combos), "cv_folds": args.cv_folds, "split": args.split,
        "mp_variant": mp_variant, "dev_pairs": len(dev_df), "test_pairs_untouched": len(test_df),
        "args": args_to_dict(args),
    })
    pd.concat([held.assign(fold=i) for i, (_, held) in enumerate(folds, 1)]) \
        .to_csv(cv_root / "fold_assignments.csv", index=False)

    mp_edge_types = build_mp_edge_types(args.max_atc_level, mp_variant == "hierarchy+interaction")
    graph_builder = DDIGraphData(mp_edge_types)

    rows = []
    for ti, params in enumerate(combos, 1):
        trial_dir = cv_root / trial_name(ti, params)
        write_json(trial_dir / "config.json", params)
        records = []
        for fi, (train_part, heldout) in enumerate(folds, 1):
            fold_dir = trial_dir / f"fold_{fi}"
            metrics_path = fold_dir / "metrics.json"
            if metrics_path.exists():                       # resume support
                record = json.loads(metrics_path.read_text(encoding="utf-8"))
                records.append(record)
                print(f"[trial {ti}/{len(combos)} | fold {fi}/{args.cv_folds}] "
                      f"already done: macro-F1={record['heldout_macro_f1']:.4f}")
                continue

            run_args = argparse.Namespace(**vars(args))
            for k, v in params.items():
                setattr(run_args, k, v)
            run_args.output_dir = fold_dir

            tr, va = inner_split(train_part, args.seed + fi)
            held_keys = pair_keys(heldout)
            assert not (pair_keys(tr) & held_keys) and not (pair_keys(va) & held_keys), \
                "Leakage: a held-out pair is also in train/val"

            set_seed(args.seed + fi)   # same init for every configuration of this fold
            model = build_model(run_args, graph_data, mp_edge_types, device)
            res = train(model, graph_builder, graph_data, tr, va, heldout, device, run_args, tag,
                        verbose=args.cv_verbose)
            tm = res["test_metrics"]
            record = {
                "trial": ti, "fold": fi, "params": params,
                "n_train": len(tr), "n_inner_val": len(va), "n_heldout": len(heldout),
                "best_epoch": res["best_epoch"], "best_inner_val_f1": float(res["best_val_f1"]),
                "heldout_macro_f1": float(tm["macro_f1"]),
                "heldout_accuracy": float(tm["accuracy"]),
                "heldout_per_class_f1": [float(x) for x in tm["per_class_f1"]],
                "history": {k: [float(x) for x in v] for k, v in res["history"].items()},
            }
            write_json(metrics_path, record)
            if not args.cv_no_plots:
                plot_results(res["history"], tm, fold_dir, tag)
            records.append(record)
            print(f"[trial {ti}/{len(combos)} | fold {fi}/{args.cv_folds}] {params} -> "
                  f"held-out macro-F1={record['heldout_macro_f1']:.4f} (best epoch {res['best_epoch']})")

        summary = summarize_folds(records)
        write_json(trial_dir / "summary.json", {"params": params, **summary})
        print(f"  trial {ti} mean macro-F1 = {summary['mean_macro_f1']:.4f} "
              f"± {summary['std_macro_f1']:.4f}   {params}")
        rows.append({"trial": ti, "folder": trial_dir.name, **params, **summary})

    results = pd.DataFrame(rows).drop(columns=["fold_macro_f1"])
    results = results.sort_values(["mean_macro_f1", "std_macro_f1"], ascending=[False, True]).reset_index(drop=True)
    results.to_csv(cv_root / "cv_results.csv", index=False)
    print(f"\nTop configurations ({mp_variant}):")
    show = [k for k in ["trial", *sorted(grid), "mean_macro_f1", "std_macro_f1", "mean_best_epoch"]]
    print(results[show].head(5).to_string(index=False))

    best = results.iloc[0]
    best_params = {k: GRID_TYPES[k](best[k]) for k in grid}
    write_json(cv_root / "best_config.json", {
        "params": best_params, "mean_macro_f1": float(best["mean_macro_f1"]),
        "std_macro_f1": float(best["std_macro_f1"]), "folder": str(best["folder"]),
    })

    # ---- retrain the best configuration once on the whole development set, test ONCE
    print(f"\nRetraining best configuration {best_params} on the development set; evaluating on the test set once...")
    final_dir = cv_root / "final_best"
    final_args = argparse.Namespace(**vars(args))
    for k, v in best_params.items():
        setattr(final_args, k, v)
    final_args.output_dir = final_dir
    tr, va = inner_split(dev_df, args.seed)
    set_seed(args.seed)
    model = build_model(final_args, graph_data, mp_edge_types, device)
    res = train(model, graph_builder, graph_data, tr, va, test_df, device, final_args, tag, verbose=args.cv_verbose)
    tm = res["test_metrics"]
    plot_results(res["history"], tm, final_dir, tag)
    baselines = run_baselines(dev_df, test_df, substance_atc, args.max_atc_level)
    final = {
        "params": best_params, "cv_mean_macro_f1": float(best["mean_macro_f1"]),
        "cv_std_macro_f1": float(best["std_macro_f1"]), "best_epoch": res["best_epoch"],
        "test_macro_f1": float(tm["macro_f1"]), "test_accuracy": float(tm["accuracy"]),
        "test_per_class_f1": [float(x) for x in tm["per_class_f1"]],
        "baselines": baselines,
        "history": {k: [float(x) for x in v] for k, v in res["history"].items()},
    }
    write_json(final_dir / "metrics.json", final)
    print(f"FINAL ({mp_variant}) test macro-F1 = {final['test_macro_f1']:.4f} "
          f"(CV estimate {final['cv_mean_macro_f1']:.4f} ± {final['cv_std_macro_f1']:.4f}); "
          f"ATC backoff = {baselines['atc_backoff']['macro_f1']:.4f}")
    return {"best_params": best_params, **{k: final[k] for k in
            ("cv_mean_macro_f1", "cv_std_macro_f1", "test_macro_f1", "test_accuracy", "test_per_class_f1")}}


# --------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Train GNN for DDI severity prediction")
    parser.add_argument("--db", type=Path, required=True, help="Path to medication_kg.sqlite")
    parser.add_argument("--output-dir", type=Path, default=Path("scripts/train/outputs"))
    parser.add_argument("--max-atc-level", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--split", type=str, default="random", choices=["random", "cold_start"])
    parser.add_argument("--cold-start-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=5e-3,
                        help="learning rate (was 1e-3; with few steps per epoch that was too low)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30, help="epochs without improvement")
    parser.add_argument("--min-epochs", type=int, default=30,
                        help="early stopping is disabled before this epoch")
    parser.add_argument("--supervision-ratio", type=float, default=0.2,
                        help="fraction of training pairs used as targets per step; "
                             "1/ratio = optimizer steps per epoch")
    parser.add_argument("--use-substance-id-embedding", action="store_true")
    parser.add_argument("--mp-edges", type=str, default="hierarchy+interaction",
                        choices=["hierarchy", "hierarchy+interaction"])
    parser.add_argument("--run-both-mp", action="store_true",
                        help="run both mp-edges variants and compare")

    cv = parser.add_argument_group("cross-validation (hyper-parameter search)")
    cv.add_argument("--cv", action="store_true", help="run K-fold CV hyper-parameter search instead of a single run")
    cv.add_argument("--cv-folds", type=int, default=5)
    cv.add_argument("--grid", action="append", default=None, metavar="NAME=V1,V2",
                    help=f"search space, repeat per hyper-parameter. Names: {sorted(GRID_TYPES)}. "
                         f"Default: {DEFAULT_GRID}")
    cv.add_argument("--max-trials", type=int, default=None,
                    help="evaluate only a random subset of N configurations from the grid")
    cv.add_argument("--cv-name", type=str, default=None,
                    help="name of the run folder under outputs/cv/. Re-use a name to RESUME an interrupted search "
                         "(finished folds are skipped). Default: timestamp")
    cv.add_argument("--cv-no-plots", action="store_true", help="do not save per-fold images")
    cv.add_argument("--cv-verbose", action="store_true", help="print every epoch of every CV run")
    args = parser.parse_args()

    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.cv_name is None:
        args.cv_name = "cv_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    graph_data, train_df, val_df, test_df, substance_atc = prepare_data(
        args.db, args.max_atc_level, args.split, args.seed, args.cold_start_frac,
        args.use_substance_id_embedding,
    )

    save_split(train_df, val_df, test_df, args.output_dir)
    print(f"Split saved to {args.output_dir / 'split.csv'}")

    mp_variants = ["hierarchy+interaction", "hierarchy"] if args.run_both_mp else [args.mp_edges]

    # ------------------------------------------------------------------ cross-validation mode
    if args.cv:
        overall = {}
        for mp_variant in mp_variants:
            overall[mp_variant] = run_cv_for_variant(
                args, graph_data, train_df, val_df, test_df, substance_atc, device, mp_variant)
        write_json(args.output_dir / "cv" / args.cv_name / "cv_overall.json",
                   {"args": args_to_dict(args), "results": overall})
        print(f"\nAll CV results are in {args.output_dir / 'cv' / args.cv_name}")
        return

    # ------------------------------------------------------------------ single-run mode
    baseline_results = run_baselines(train_df, test_df, substance_atc, args.max_atc_level)
    all_results = {"baselines": baseline_results}

    for mp_variant in mp_variants:
        tag = mp_variant.replace("+", "_")
        print(f"\n{'=' * 60}\nTraining with mp-edges={mp_variant}\n{'=' * 60}")
        set_seed(args.seed)  # same init for both variants

        mp_edge_types = build_mp_edge_types(args.max_atc_level, mp_variant == "hierarchy+interaction")
        graph_builder = DDIGraphData(mp_edge_types)
        model = build_model(args, graph_data, mp_edge_types, device)
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        results = train(model, graph_builder, graph_data, train_df, val_df, test_df,
                        device, args, tag)
        plot_results(results["history"], results["test_metrics"], args.output_dir, tag)

        tm = results["test_metrics"]
        all_results[mp_variant] = {
            "best_epoch": results["best_epoch"],
            "best_val_f1": results["best_val_f1"],
            "test_accuracy": tm["accuracy"],
            "test_macro_f1": tm["macro_f1"],
            "test_per_class_f1": tm["per_class_f1"],
        }
        print(f"\nResults for {mp_variant}:")
        print(f"  Best epoch: {results['best_epoch']}")
        print(f"  Best val F1: {results['best_val_f1']:.4f}")
        print(f"  Test accuracy: {tm['accuracy']:.4f}")
        print(f"  Test macro-F1: {tm['macro_f1']:.4f}")
        print(f"  Test per-class F1: {tm['per_class_f1']}")

    print("\n" + "=" * 80 + "\nFINAL RESULTS SUMMARY\n" + "=" * 80)
    print(f"{'Model':<25} {'Macro-F1':>10} {'Accuracy':>10} {'Major':>8} {'Moderate':>10} {'Minor':>8}")
    print("-" * 80)
    for name, res in all_results.items():
        if name == "baselines":
            continue
        f = res["test_per_class_f1"]
        print(f"{name:<25} {res['test_macro_f1']:>10.4f} {res['test_accuracy']:>10.4f} "
              f"{f[0]:>8.4f} {f[1]:>10.4f} {f[2]:>8.4f}")
    for name in ["majority", "atc_backoff"]:
        res = all_results["baselines"][name]
        f = res["per_class_f1"]
        print(f"{name:<25} {res['macro_f1']:>10.4f} {res['accuracy']:>10.4f} "
              f"{f[0]:>8.4f} {f[1]:>10.4f} {f[2]:>8.4f}")

    with open(args.output_dir / "metrics.json", "w") as f:
        json.dump({"args": args_to_dict(args), "results": all_results}, f, indent=2)
    print(f"\nMetrics saved to {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()