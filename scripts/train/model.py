"""GNN model for DDI severity prediction using PyTorch Geometric.

Architecture:
- Relational GCN (RGCNConv) for message passing on heterogeneous graph
- ATC nodes have learnable embeddings
- Substance nodes: initial features = mean of ancestor ATC embeddings
- Edge classifier head: symmetric concat [h_a + h_b, h_a * h_b, |h_a - h_b|] -> MLP -> 3 logits
"""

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
        for i in range(n_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim
            self.rgcn_layers.append(
                RGCNConv(in_dim, hidden_dim, num_relations=n_relations, num_bases=min(8, n_relations))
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
        n_atc = self.n_atc
        n_substances = self.n_substances
        total_nodes = n_atc + n_substances

        # Start with ATC embeddings
        x = torch.zeros(total_nodes, self.hidden_dim, device=device)
        x[:n_atc] = self.atc_embedding.weight

        # Substance features: mean of ancestor ATC embeddings
        for substance, ancestors in substance_to_ancestors.items():
            s_idx = substance_to_idx[substance]
            ancestor_indices = [atc_to_idx[a] for a in ancestors]
            if ancestor_indices:
                # Mean of ancestor embeddings (which are slices of atc_embedding.weight)
                x[s_idx] = x[ancestor_indices].mean(dim=0)

            # Add substance ID embedding if enabled
            if self.use_substance_id_embedding:
                local_idx = s_idx - n_atc
                subst_emb = self.substance_id_embedding(torch.tensor(local_idx, device=device))
                x[s_idx] = x[s_idx] + self.substance_proj(subst_emb)

        return x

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

        # Edge classification
        pair_logits = []
        for a_idx, b_idx in pair_indices:
            h_a = h[a_idx]
            h_b = h[b_idx]

            # Symmetric combination: [h_a + h_b, h_a * h_b, |h_a - h_b|]
            combined = torch.cat([
                h_a + h_b,
                h_a * h_b,
                torch.abs(h_a - h_b)
            ], dim=0)

            logits = self.classifier(combined)
            pair_logits.append(logits)

        return torch.stack(pair_logits)  # [n_pairs, 3]


class DDIGraphData:
    """
    Helper class to build the homogeneous graph representation for RGCNConv.

    We map heterogeneous edge types to integer relation IDs.
    """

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
        Build PyG Data object with homogeneous graph.

        Args:
            graph_data: Output from build_graph_data()
            train_pairs_for_mp: Training pairs to use as interaction edges for MP
                               (excludes supervision pairs for this step)
            device: Target device

        Returns:
            edge_index: [2, n_edges]
            edge_type: [n_edges] relation IDs
            pair_indices: List of (a_idx, b_idx) for supervision
            labels: Tensor of labels for supervision
        """
        # Build edges (NO node features - model computes them from embeddings)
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

        # 2. Interaction edges (only from train_pairs_for_mp)
        # These are substance-substance edges with relation type based on severity
        for a_idx, b_idx, sev in train_pairs_for_mp:
            rel_name = f"interaction_sev{sev}"
            if rel_name in self.relation_to_id:
                rel_id = self.relation_to_id[rel_name]
                # Add both directions
                edge_list.append(torch.tensor([[a_idx, b_idx], [b_idx, a_idx]], dtype=torch.long, device=device))
                edge_type_list.append(torch.tensor([rel_id, rel_id], dtype=torch.long, device=device))

        if edge_list:
            edge_index = torch.cat(edge_list, dim=1)
            edge_type = torch.cat(edge_type_list, dim=0)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
            edge_type = torch.empty((0,), dtype=torch.long, device=device)

        # Supervision pairs (all training pairs)
        pair_indices = graph_data["train_pair_indices"]
        labels = torch.tensor(graph_data["train_labels"], dtype=torch.long, device=device)

        return edge_index, edge_type, pair_indices, labels


def create_ddi_graph_builder(graph_data: Dict, mp_edge_types: List[str]) -> DDIGraphData:
    """Factory function to create graph builder."""
    return DDIGraphData(mp_edge_types)