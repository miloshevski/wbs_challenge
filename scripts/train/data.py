"""Data loading and graph construction for DDI severity prediction.

This module handles:
1. Loading the SQLite database (READ-ONLY)
2. Mapping substances to ATC codes (levels 1-3)
3. Building the heterogeneous graph with substance and ATC nodes
4. Creating train/val/test splits with proper leakage prevention
"""

import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import json


# Severity mapping
SEVERITY_TO_IDX = {"Major": 0, "Moderate": 1, "Minor": 2}
IDX_TO_SEVERITY = {v: k for k, v in SEVERITY_TO_IDX.items()}


def load_db(db_path: Path) -> sqlite3.Connection:
    """Open SQLite database in read-only mode."""
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def get_substance_atc_mapping(conn: sqlite3.Connection, max_atc_level: int = 3) -> Dict[str, str]:
    """
    Map each DDInter substance to its most frequent ATC code from single-ingredient products.

    Args:
        conn: Read-only SQLite connection
        max_atc_level: Maximum ATC level to use (1, 2, or 3)

    Returns:
        Dict mapping ddinter_id -> ATC code truncated to max_atc_level
    """
    # Get accepted ingredients from single-ingredient products with non-empty ATC codes
    query = """
    SELECT pi.ddinter_id, p.code
    FROM product_ingredients pi
    JOIN products p ON pi.product_id = p.product_id
    WHERE pi.accepted = 1 AND p.component_count = 1 AND p.code != ''
    """
    df = pd.read_sql_query(query, conn)

    if df.empty:
        return {}

    # Truncate ATC codes to max_atc_level
    # Level 1: 1 char (A), Level 2: 3 chars (A10), Level 3: 4 chars (A10B)
    def truncate_atc(code: str, level: int) -> str:
        if level == 1:
            return code[0] if len(code) >= 1 else ""
        elif level == 2:
            return code[:3] if len(code) >= 3 else code
        elif level == 3:
            return code[:4] if len(code) >= 4 else code
        return code

    df["atc_truncated"] = df["code"].apply(lambda x: truncate_atc(x, max_atc_level))
    df = df[df["atc_truncated"] != ""]

    # Find most frequent ATC code per substance
    freq = df.groupby(["ddinter_id", "atc_truncated"]).size().reset_index(name="count")
    idx = freq.groupby("ddinter_id")["count"].idxmax()
    most_freq = freq.loc[idx].set_index("ddinter_id")["atc_truncated"].to_dict()

    return most_freq


def get_labeled_pairs(conn: sqlite3.Connection, substance_atc: Dict[str, str]) -> pd.DataFrame:
    """
    Get all labeled interaction pairs where both substances have ATC codes.

    Returns:
        DataFrame with columns: drug_a_id, drug_b_id, severity, severity_idx
    """
    query = """
    SELECT drug_a_id, drug_b_id, severity
    FROM registry_interactions
    WHERE severity != 'Unknown'
    """
    df = pd.read_sql_query(query, conn)

    # Filter to pairs where both substances have ATC codes
    valid_substances = set(substance_atc.keys())
    df = df[df["drug_a_id"].isin(valid_substances) & df["drug_b_id"].isin(valid_substances)]

    # Ensure canonical ordering (a < b) for consistency
    df["a"], df["b"] = zip(*df.apply(lambda r: sorted([r["drug_a_id"], r["drug_b_id"]]), axis=1))
    df["severity_idx"] = df["severity"].map(SEVERITY_TO_IDX)

    return df[["a", "b", "severity", "severity_idx"]].reset_index(drop=True)


def build_atc_hierarchy(substance_atc: Dict[str, str], max_atc_level: int) -> Tuple[Dict[str, int], Dict[str, List[str]]]:
    """
    Build ATC hierarchy nodes and substance->ATC ancestor mapping.

    Returns:
        atc_to_idx: Mapping from ATC code (e.g., "A", "A10", "A10B") to node index
        substance_to_ancestors: Mapping from substance -> list of ATC ancestor codes (level 1 to max_level)
    """
    all_atc_codes = set()
    substance_to_ancestors = {}

    for substance, atc3 in substance_atc.items():
        ancestors = []
        if max_atc_level >= 1:
            ancestors.append(atc3[0])  # Level 1
        if max_atc_level >= 2:
            ancestors.append(atc3[:3])  # Level 2
        if max_atc_level >= 3:
            ancestors.append(atc3[:4])  # Level 3
        substance_to_ancestors[substance] = ancestors
        all_atc_codes.update(ancestors)

    # Assign indices: ATC nodes first (0 to n_atc-1), then substance nodes
    atc_codes_sorted = sorted(all_atc_codes)
    atc_to_idx = {code: i for i, code in enumerate(atc_codes_sorted)}

    return atc_to_idx, substance_to_ancestors


def build_graph_data(
    conn: sqlite3.Connection,
    substance_atc: Dict[str, str],
    train_pairs: pd.DataFrame,
    max_atc_level: int = 3,
    use_substance_id_embedding: bool = False,
    mp_edges: str = "hierarchy+interaction",
) -> Dict:
    """
    Build the heterogeneous graph data structure for PyG.

    Args:
        conn: Database connection
        substance_atc: Mapping substance -> ATC level-3 code
        train_pairs: Training pairs DataFrame with columns a, b, severity_idx
        max_atc_level: Maximum ATC level to use
        use_substance_id_embedding: Whether to add learnable substance ID embeddings
        mp_edges: "hierarchy+interaction" or "hierarchy" (for ablation)

    Returns:
        Dictionary with graph data for PyG HeteroData
    """
    # Build ATC hierarchy
    atc_to_idx, substance_to_ancestors = build_atc_hierarchy(substance_atc, max_atc_level)
    n_atc = len(atc_to_idx)

    # Substance nodes: assign indices after ATC nodes
    substances = sorted(substance_atc.keys())
    substance_to_idx = {s: n_atc + i for i, s in enumerate(substances)}
    n_substances = len(substances)
    n_total_nodes = n_atc + n_substances

    # --- Node features ---
    # ATC nodes: learnable embeddings (initialized randomly, will be trained)
    # Substance nodes: initial feature = mean of ancestor ATC embeddings
    # If use_substance_id_embedding: add learnable embedding per substance

    # --- Edges ---
    edge_index_dict = {}
    edge_type_dict = {}  # For relational conv

    # 1. Hierarchy edges: substance -> ATC ancestors (bidirectional)
    # Relation types: "substance_to_atc_L1", "substance_to_atc_L2", "substance_to_atc_L3", and reverse
    hier_edges = defaultdict(list)

    for substance, ancestors in substance_to_ancestors.items():
        s_idx = substance_to_idx[substance]
        for level, atc_code in enumerate(ancestors, 1):
            a_idx = atc_to_idx[atc_code]
            rel_name = f"substance_to_atc_L{level}"
            hier_edges[rel_name].append((s_idx, a_idx))
            hier_edges[f"{rel_name}_rev"].append((a_idx, s_idx))

    for rel, edges in hier_edges.items():
        if edges:
            src, dst = zip(*edges)
            edge_index_dict[("substance", rel, "atc") if "rev" not in rel else ("atc", rel, "substance")] = \
                torch.tensor([src, dst], dtype=torch.long)

    # 2. Interaction edges (only from training pairs, added per training step to avoid leakage)
    # We'll build the full interaction edge index here, but training loop will mask out
    # the supervision pairs each step.
    if mp_edges == "hierarchy+interaction":
        train_edges_by_sev = defaultdict(list)
        for _, row in train_pairs.iterrows():
            a_idx = substance_to_idx[row["a"]]
            b_idx = substance_to_idx[row["b"]]
            sev = row["severity_idx"]
            rel_name = f"interaction_sev{sev}"  # 0=Major, 1=Moderate, 2=Minor
            train_edges_by_sev[rel_name].append((a_idx, b_idx))
            train_edges_by_sev[rel_name].append((b_idx, a_idx))  # undirected

        for rel, edges in train_edges_by_sev.items():
            if edges:
                src, dst = zip(*edges)
                edge_index_dict[("substance", rel, "substance")] = \
                    torch.tensor([src, dst], dtype=torch.long)

    # Supervision labels: for each training pair, we need the target
    # We'll create edge label indices for the classifier head
    train_pair_indices = []
    train_labels = []
    for _, row in train_pairs.iterrows():
        a_idx = substance_to_idx[row["a"]]
        b_idx = substance_to_idx[row["b"]]
        train_pair_indices.append((a_idx, b_idx))
        train_labels.append(row["severity_idx"])

    return {
        "n_atc": n_atc,
        "n_substances": n_substances,
        "n_total_nodes": n_total_nodes,
        "atc_to_idx": atc_to_idx,
        "substance_to_idx": substance_to_idx,
        "substance_to_ancestors": substance_to_ancestors,
        "edge_index_dict": edge_index_dict,
        "train_pair_indices": train_pair_indices,
        "train_labels": train_labels,
    }


def create_split(
    pairs_df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.1,  # 10% of train
    seed: int = 42,
    cold_start: bool = False,
    cold_start_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Create train/val/test splits with stratification.

    Args:
        pairs_df: DataFrame with columns a, b, severity_idx
        test_size: Fraction for test set
        val_size: Fraction of remaining train for validation
        seed: Random seed
        cold_start: If True, hold out substances (not pairs)
        cold_start_frac: Fraction of substances to hold out

    Returns:
        train_df, val_df, test_df
    """
    np.random.seed(seed)

    if cold_start:
        # Cold start: hold out substances
        all_substances = set(pairs_df["a"]) | set(pairs_df["b"])
        n_holdout = int(len(all_substances) * cold_start_frac)
        holdout_substances = set(np.random.choice(list(all_substances), n_holdout, replace=False))

        # Test = pairs containing at least one holdout substance
        test_mask = pairs_df["a"].isin(holdout_substances) | pairs_df["b"].isin(holdout_substances)
        test_df = pairs_df[test_mask].copy()
        train_val_df = pairs_df[~test_mask].copy()

        # Stratified split of train_val into train/val
        from sklearn.model_selection import train_test_split
        train_df, val_df = train_test_split(
            train_val_df, test_size=val_size, stratify=train_val_df["severity_idx"], random_state=seed
        )
    else:
        # Standard pair-level split
        from sklearn.model_selection import train_test_split
        train_val_df, test_df = train_test_split(
            pairs_df, test_size=test_size, stratify=pairs_df["severity_idx"], random_state=seed
        )
        train_df, val_df = train_test_split(
            train_val_df, test_size=val_size/(1-test_size), stratify=train_val_df["severity_idx"], random_state=seed
        )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_split(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path):
    """Save split to CSV with split column."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df = train_df.copy()
    train_df["split"] = "train"
    val_df = val_df.copy()
    val_df["split"] = "val"
    test_df = test_df.copy()
    test_df["split"] = "test"

    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    combined.to_csv(output_dir / "split.csv", index=False)


def load_split(split_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load split from CSV."""
    df = pd.read_csv(split_path)
    train_df = df[df["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    val_df = df[df["split"] == "val"].drop(columns=["split"]).reset_index(drop=True)
    test_df = df[df["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)
    return train_df, val_df, test_df


def verify_split(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame):
    """Verify no pair appears in more than one split."""
    def pair_set(df):
        return set(zip(df["a"], df["b"]))

    train_pairs = pair_set(train_df)
    val_pairs = pair_set(val_df)
    test_pairs = pair_set(test_df)

    assert len(train_pairs & val_pairs) == 0, "Train/val overlap!"
    assert len(train_pairs & test_pairs) == 0, "Train/test overlap!"
    assert len(val_pairs & test_pairs) == 0, "Val/test overlap!"

    # Also check reverse pairs
    train_pairs_rev = set((b, a) for a, b in train_pairs)
    val_pairs_rev = set((b, a) for a, b in val_pairs)
    test_pairs_rev = set((b, a) for a, b in test_pairs)

    assert len(train_pairs & val_pairs_rev) == 0, "Train/val reverse overlap!"
    assert len(train_pairs & test_pairs_rev) == 0, "Train/test reverse overlap!"
    assert len(val_pairs & test_pairs_rev) == 0, "Val/test reverse overlap!"

    print("Split verification passed: no overlapping pairs.")


import torch  # Import here to avoid circular import issues


def compute_class_weights(train_labels: List[int]) -> torch.Tensor:
    """Compute inverse frequency class weights for imbalanced data."""
    labels = np.array(train_labels)
    n_classes = 3
    counts = np.bincount(labels, minlength=n_classes)
    weights = len(labels) / (n_classes * counts)
    # Handle any zero counts
    weights[counts == 0] = 1.0
    return torch.tensor(weights, dtype=torch.float)


# ============ ATC Backoff Baseline ============

def atc_backoff_baseline(
    train_pairs: pd.DataFrame,
    test_pairs: pd.DataFrame,
    substance_atc: Dict[str, str],
    max_atc_level: int = 3,
) -> np.ndarray:
    """
    ATC backoff baseline (no learning).

    For each test pair, look up most common severity among train pairs with same
    unordered ATC level-3 pair. Back off to level 2, then level 1, then global majority.
    """
    # Precompute majority severity for each ATC pair at each level
    def get_atc_pair_key(a, b, level):
        atc_a = substance_atc[a][:level] if level == 1 else (substance_atc[a][:3] if level == 2 else substance_atc[a][:4])
        atc_b = substance_atc[b][:level] if level == 1 else (substance_atc[b][:3] if level == 2 else substance_atc[b][:4])
        return tuple(sorted([atc_a, atc_b]))

    # Level 3 lookup table
    level3_counts = defaultdict(lambda: defaultdict(int))
    level2_counts = defaultdict(lambda: defaultdict(int))
    level1_counts = defaultdict(lambda: defaultdict(int))
    global_counts = defaultdict(int)

    for _, row in train_pairs.iterrows():
        a, b, sev = row["a"], row["b"], row["severity_idx"]
        global_counts[sev] += 1

        key3 = get_atc_pair_key(a, b, 3)
        level3_counts[key3][sev] += 1

        key2 = get_atc_pair_key(a, b, 2)
        level2_counts[key2][sev] += 1

        key1 = get_atc_pair_key(a, b, 1)
        level1_counts[key1][sev] += 1

    # Majority class at each level
    level3_majority = {k: max(v, key=v.get) for k, v in level3_counts.items()}
    level2_majority = {k: max(v, key=v.get) for k, v in level2_counts.items()}
    level1_majority = {k: max(v, key=v.get) for k, v in level1_counts.items()}
    global_majority = max(global_counts, key=global_counts.get)

    # Predict for test pairs
    preds = []
    for _, row in test_pairs.iterrows():
        a, b = row["a"], row["b"]

        key3 = get_atc_pair_key(a, b, 3)
        if key3 in level3_majority:
            preds.append(level3_majority[key3])
            continue

        key2 = get_atc_pair_key(a, b, 2)
        if key2 in level2_majority:
            preds.append(level2_majority[key2])
            continue

        key1 = get_atc_pair_key(a, b, 1)
        if key1 in level1_majority:
            preds.append(level1_majority[key1])
            continue

        preds.append(global_majority)

    return np.array(preds)


def majority_baseline(train_pairs: pd.DataFrame, test_pairs: pd.DataFrame) -> np.ndarray:
    """Majority class baseline."""
    majority = train_pairs["severity_idx"].mode()[0]
    return np.full(len(test_pairs), majority)