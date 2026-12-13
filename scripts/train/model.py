"""GNN model for DDI severity prediction using PyTorch Geometric.

Architecture:
- Relational GCN (RGCNConv) for message passing on heterogeneous graph
- ATC nodes have learnable embeddings
- Substance nodes: initial features = mean of ancestor ATC embeddings
- Edge classifier head: symmetric concat [h_a + h_b, h_a * h_b, |h_a - h_b|] -> MLP -> 3 logits

This version computes exactly the same thing as the first one, but without Python loops over
substances / pairs / edges (initial features, classifier head and interaction-edge construction
are vectorized), which makes training and cross-validation much faster.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv
from typing import Dict, List, Tuple


class DDIGNN(nn.Module):
    """
    Relational GNN for DDI severity classification.

    Graph structure:
    - Node types: "atc", "substance"
    - Edge types: hierarchy edges (substance->atc_L1, atc_L1->substance, etc.)
                 + interaction edges (substance->substance per severity)
    - Node ids are global: ATC nodes are 0..n_atc-1, substance nodes follow (n_atc..).
    """

    def __init__(
        self,
        n_atc: int,
        n_substances: int,
        hidden_dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.3,
        n_relations: int = 0,
        use_substance_id_embedding: bool = False,
        substance_embedding_dim: int = 32,
    ):
        super().__init__()

        self.n_atc = n_atc
        self.n_substances = n_substances
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.use_substance_id_embedding = use_substance_id_embedding

        # --- Node embeddings ---
        # ATC nodes: learnable embeddings
        self.atc_embedding = nn.Embedding(n_atc, hidden_dim)

        # Substance nodes: optional learnable ID embedding
        if use_substance_id_embedding:
            self.substance_id_embedding = nn.Embedding(n_substances, substance_embedding_dim)
            self.substance_proj = nn.Linear(substance_embedding_dim, hidden_dim)
        else:
            self.substance_id_embedding = None
            self.substance_proj = None

        # --- Message Passing Layers (RGCNConv on homogeneous graph) ---
        self.rgcn_layers = nn.ModuleList()
        for _ in range(n_layers):
            self.rgcn_layers.append(
                RGCNConv(hidden_dim, hidden_dim, num_relations=n_relations, num_bases=min(8, n_relations))
            )

        # --- Classifier Head ---
        # Input: concat [h_a + h_b, h_a * h_b, |h_a - h_b|] -> 3 * hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 3)  # 3 classes: Major, Moderate, Minor
        )

        # Initialize embeddings
        nn.init.xavier_uniform_(self.atc_embedding.weight)
        if self.substance_id_embedding is not None:
            nn.init.xavier_uniform_(self.substance_id_embedding.weight)

        # Cache for the (static) substance -> ancestor index tensors
        self._anc_cache = None

    def _ancestor_index(self, substance_to_ancestors, atc_to_idx, substance_to_idx, device):
        """Padded index tensors describing every substance's ATC ancestors (built once, then cached)."""
        c = self._anc_cache
        if (c is not None and c["s2a"] is substance_to_ancestors and c["a2i"] is atc_to_idx
                and c["s2i"] is substance_to_idx and c["device"] == device):
            return c

        substances = list(substance_to_ancestors.keys())
        sub_idx = torch.tensor([substance_to_idx[s] for s in substances], dtype=torch.long)
        k = max([len(substance_to_ancestors[s]) for s in substances] + [1])
        anc = torch.zeros(len(substances), k, dtype=torch.long)
        mask = torch.zeros(len(substances), k)
        for i, s in enumerate(substances):
            idxs = [atc_to_idx[a] for a in substance_to_ancestors[s]]
            if idxs:
                anc[i, :len(idxs)] = torch.tensor(idxs, dtype=torch.long)
                mask[i, :len(idxs)] = 1.0
        assert int(anc.max()) < self.n_atc, "ATC ancestor index must point to an ATC node (0..n_atc-1)"
        assert int(sub_idx.min()) >= self.n_atc, "substance node ids must come after the ATC nodes"

        self._anc_cache = {
            "s2a": substance_to_ancestors, "a2i": atc_to_idx, "s2i": substance_to_idx, "device": device,
            "sub_idx": sub_idx.to(device), "anc": anc.to(device), "mask": mask.to(device),
        }
        return self._anc_cache

    def compute_initial_features(
        self,
        substance_to_ancestors: Dict[str, List[str]],
        atc_to_idx: Dict[str, int],
        substance_to_idx: Dict[str, int],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Compute initial node features for all nodes (ATC + substances).

        ATC nodes: learnable embeddings
        Substance nodes: mean of ancestor ATC embeddings (+ optional substance ID embedding)
        """
        c = self._ancestor_index(substance_to_ancestors, atc_to_idx, substance_to_idx, device)
        atc_w = self.atc_embedding.weight                                   # [n_atc, H]

        # mean of the ancestors' embeddings (substances with no ancestors keep a zero vector)
        emb = atc_w[c["anc"]] * c["mask"].unsqueeze(-1)                      # [S, K, H]
        sub_feat = emb.sum(dim=1) / c["mask"].sum(dim=1, keepdim=True).clamp(min=1.0)

        if self.use_substance_id_embedding:
            local_idx = c["sub_idx"] - self.n_atc
            sub_feat = sub_feat + self.substance_proj(self.substance_id_embedding(local_idx))

        x = torch.cat([atc_w, torch.zeros(self.n_substances, self.hidden_dim, device=device,
                                          dtype=atc_w.dtype)], dim=0)
        return x.index_copy(0, c["sub_idx"], sub_feat)

    def forward(
        self,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        pair_indices: List[Tuple[int, int]],
        substance_to_ancestors: Dict[str, List[str]],
        atc_to_idx: Dict[str, int],
        substance_to_idx: Dict[str, int],
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            edge_index: Edge indices [2, n_edges] for message passing
            edge_type: Relation type for each edge [n_edges]
            pair_indices: List of (a_idx, b_idx) pairs to classify
            substance_to_ancestors: Mapping substance -> list of ATC ancestor codes
            atc_to_idx: Mapping ATC code -> node index
            substance_to_idx: Mapping substance -> node index

        Returns:
            Logits for each pair [n_pairs, 3]
        """
        device = edge_index.device

        # Compute initial features from embeddings (this connects embeddings to graph)
        h = self.compute_initial_features(
            substance_to_ancestors, atc_to_idx, substance_to_idx, device
        )

        # Message passing
        for i, layer in enumerate(self.rgcn_layers):
            h = layer(h, edge_index, edge_type)
            if i < self.n_layers - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)

        # Edge classification (all pairs at once)
        pairs = torch.as_tensor(pair_indices, dtype=torch.long, device=device).reshape(-1, 2)
        if pairs.shape[0] == 0:
            return h.new_zeros((0, 3))
        h_a = h[pairs[:, 0]]
        h_b = h[pairs[:, 1]]

        # Symmetric combination: [h_a + h_b, h_a * h_b, |h_a - h_b|]
        combined = torch.cat([h_a + h_b, h_a * h_b, torch.abs(h_a - h_b)], dim=1)
        return self.classifier(combined)  # [n_pairs, 3]


class DDIGraphData:
    """
    Helper class to build the homogeneous graph representation for RGCNConv.

    We map heterogeneous edge types to integer relation IDs.
    """

    INTERACTION_PREFIX = "interaction_sev"

    def __init__(self, mp_edge_types: List[str]):
        """
        Args:
            mp_edge_types: List of relation names used for message passing
                          e.g., ["substance_to_atc_L1", "substance_to_atc_L1_rev",
                                 "substance_to_atc_L2", "substance_to_atc_L2_rev",
                                 "substance_to_atc_L3", "substance_to_atc_L3_rev",
                                 "interaction_sev0", "interaction_sev1", "interaction_sev2"]
        """
        self.relation_to_id = {rel: i for i, rel in enumerate(mp_edge_types)}
        self.n_relations = len(mp_edge_types)

    def build_pyg_data(
        self,
        graph_data: Dict,
        train_pairs_for_mp: List[Tuple[int, int, int]],  # (a, b, severity_idx) - only for MP edges
        device: torch.device,
    ):
        """
        Build the homogeneous graph for RGCNConv.

        Args:
            graph_data: Output from build_graph_data()
            train_pairs_for_mp: Training pairs to use as interaction edges for MP
                               (excludes supervision pairs for this step)
            device: Target device

        Returns:
            edge_index: [2, n_edges]
            edge_type: [n_edges] relation IDs
            pair_indices, labels: the training pairs stored in graph_data. NOTE: they do NOT depend on
                               `train_pairs_for_mp` and are not used by train.py (it indexes its own pairs).
        """
        edge_list = []
        edge_type_list = []

        # 1. Hierarchy edges (always included)
        edge_index_dict = graph_data["edge_index_dict"]
        for edge_key, edge_idx in edge_index_dict.items():
            # edge_key is like ("substance", "rel", "atc") or ("atc", "rel", "substance")
            src_type, rel, dst_type = edge_key
            if rel in self.relation_to_id:
                rel_id = self.relation_to_id[rel]
                n_edges = edge_idx.shape[1]
                edge_list.append(edge_idx.to(device))
                edge_type_list.append(torch.full((n_edges,), rel_id, dtype=torch.long, device=device))

        # 2. Interaction edges (only from train_pairs_for_mp), one relation per severity, both directions
        if len(train_pairs_for_mp) > 0:
            arr = np.asarray(train_pairs_for_mp, dtype=np.int64).reshape(-1, 3)
            for rel_name, rel_id in self.relation_to_id.items():
                if not rel_name.startswith(self.INTERACTION_PREFIX):
                    continue
                sev = int(rel_name[len(self.INTERACTION_PREFIX):])
                sel = arr[arr[:, 2] == sev]
                if len(sel) == 0:
                    continue
                src = np.concatenate([sel[:, 0], sel[:, 1]])
                dst = np.concatenate([sel[:, 1], sel[:, 0]])
                edge_list.append(torch.from_numpy(np.stack([src, dst])).to(device))
                edge_type_list.append(torch.full((src.shape[0],), rel_id, dtype=torch.long, device=device))

        if edge_list:
            edge_index = torch.cat(edge_list, dim=1)
            edge_type = torch.cat(edge_type_list, dim=0)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
            edge_type = torch.empty((0,), dtype=torch.long, device=device)

        # Kept for backward compatibility (not used by train.py)
        pair_indices = graph_data["train_pair_indices"]
        labels = torch.tensor(graph_data["train_labels"], dtype=torch.long, device=device)

        return edge_index, edge_type, pair_indices, labels


def create_ddi_graph_builder(graph_data: Dict, mp_edge_types: List[str]) -> DDIGraphData:
    """Factory function to create graph builder."""
    return DDIGraphData(mp_edge_types)