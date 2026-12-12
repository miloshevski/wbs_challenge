"""Reference solution for the severity challenge: a small 2-layer GraphSAGE (docs/challenge_spec.md, Section 8).

Fixed configuration, chosen before seeing any test or leaderboard score and never tuned on them:
  graph        nodes = drugs.csv; message edges = graded training pairs (documented interactions)
  features     multi-hot ATC prefixes at levels 1-4 (lengths 1, 3, 4, 5) + log message degree
  encoder      2 x SAGE(mean), hidden 64, ReLU, dropout 0.2
  decoder      MLP([h_a * h_b, |h_a - h_b|]) -> 4 classes (symmetric by construction)
  training     class-weighted cross-entropy, Adam lr 1e-2, up to 200 epochs, early stopping on macro-F1 of a
               stratified 10% validation split carved from train only (patience 30); 3 seeds, probabilities averaged
  leakage      each epoch, graded training edges are split 70/30 into message and supervision edges, so a pair
               never sees its own edge during message passing; at prediction time all graded training edges are messages

Uses public files only. Writes data/challenge/<version>/reference/gnn_graphsage.jsonl and reports/challenge_gnn_reference.*
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.challenge_baselines import load_public
from scripts.evaluate_submission import CLASSES, evaluate_file, macro_f1_codes

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {'hidden': 64, 'dropout': 0.2, 'lr': 1e-2, 'weight_decay': 0.0, 'epochs': 200, 'patience': 30,
          'validation_fraction': 0.1, 'message_fraction': 0.7, 'seeds': [11, 22, 33], 'atc_lengths': [1, 3, 4, 5],
          'split_seed': 20261212}
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def node_features(drug_ids, atc, lengths):
    vocabulary = sorted({code[:n] for d in drug_ids for code in atc.get(d, []) for n in lengths if len(code) >= n})
    position = {p: i for i, p in enumerate(vocabulary)}
    x = np.zeros((len(drug_ids), len(vocabulary)), dtype=np.float32)
    for row, drug in enumerate(drug_ids):
        for code in atc.get(drug, []):
            for n in lengths:
                if len(code) >= n:
                    x[row, position[code[:n]]] = 1.0
    return x, vocabulary


def normalized_adjacency(edges, n):
    """Row-normalised (mean) adjacency as a sparse tensor from an (m, 2) array of undirected edges."""
    if len(edges) == 0:
        return torch.sparse_coo_tensor(torch.zeros((2, 0), dtype=torch.long), torch.zeros(0), (n, n),
                                       check_invariants=True), np.zeros(n)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    degree = np.bincount(src, minlength=n).astype(np.float32)
    values = 1.0 / degree[src]
    adjacency = torch.sparse_coo_tensor(torch.tensor(np.vstack([src, dst]), dtype=torch.long),
                                        torch.tensor(values, dtype=torch.float32), (n, n),
                                        check_invariants=True).coalesce()
    return adjacency, degree


class SAGELayer(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.self_linear = nn.Linear(d_in, d_out)
        self.neighbor_linear = nn.Linear(d_in, d_out, bias=False)

    def forward(self, h, adjacency):
        return self.self_linear(h) + self.neighbor_linear(torch.sparse.mm(adjacency, h))


class GraphSAGEClassifier(nn.Module):
    def __init__(self, d_in, hidden, n_classes, dropout):
        super().__init__()
        self.layers = nn.ModuleList([SAGELayer(d_in, hidden), SAGELayer(hidden, hidden)])
        self.dropout = nn.Dropout(dropout)
        self.decoder = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, n_classes))

    def encode(self, x, adjacency):
        h = x
        for index, layer in enumerate(self.layers):
            h = layer(h, adjacency)
            if index < len(self.layers) - 1:
                h = self.dropout(torch.relu(h))
        return h

    def forward(self, x, adjacency, a, b):
        h = self.encode(x, adjacency)
        ha, hb = h[a], h[b]
        return self.decoder(torch.cat([ha * hb, (ha - hb).abs()], dim=1))


def with_degree(base, degree):
    return torch.tensor(np.hstack([base, np.log1p(degree)[:, None].astype(np.float32)]))


def stratified_holdout(labels, fraction, rng):
    holdout = []
    for cls in np.unique(labels):
        members = np.flatnonzero(labels == cls)
        holdout.extend(rng.choice(members, size=max(1, int(round(len(members) * fraction))), replace=False))
    mask = np.zeros(len(labels), dtype=bool)
    mask[holdout] = True
    return mask


def train_one(seed, x_base, pairs, labels, train_mask, val_mask, n_nodes, config):
    """Train one seed; returns (model, best validation macro-F1, best epoch)."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    graded = labels != CLASS_INDEX['none_documented']
    train_index = np.flatnonzero(train_mask)
    train_graded = train_index[graded[train_index]]
    train_none = train_index[~graded[train_index]]
    full_edges = pairs[train_graded]
    eval_adjacency, eval_degree = normalized_adjacency(full_edges, n_nodes)
    eval_x = with_degree(x_base, eval_degree)
    counts = np.bincount(labels[train_index], minlength=len(CLASSES)).astype(np.float32)
    weights = torch.tensor(len(train_index) / (len(CLASSES) * np.maximum(counts, 1)))
    model = GraphSAGEClassifier(x_base.shape[1] + 1, config['hidden'], len(CLASSES), config['dropout'])
    optimiser = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    val_a = torch.tensor(pairs[val_mask, 0])
    val_b = torch.tensor(pairs[val_mask, 1])
    val_y = labels[val_mask]
    best = (-1.0, 0, None)
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        shuffled = rng.permutation(train_graded)
        cut = int(round(len(shuffled) * config['message_fraction']))
        message, supervised_graded = shuffled[:cut], shuffled[cut:]
        adjacency, degree = normalized_adjacency(pairs[message], n_nodes)
        supervised = np.concatenate([supervised_graded, train_none])
        logits = model(with_degree(x_base, degree), adjacency, torch.tensor(pairs[supervised, 0]),
                       torch.tensor(pairs[supervised, 1]))
        loss = loss_fn(logits, torch.tensor(labels[supervised]))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        model.eval()
        with torch.no_grad():
            predicted = model(eval_x, eval_adjacency, val_a, val_b).argmax(dim=1).numpy()
        score = macro_f1_codes(val_y, predicted)
        if score > best[0]:
            best = (score, epoch, {k: v.clone() for k, v in model.state_dict().items()})
        elif epoch - best[1] >= config['patience']:
            break
    model.load_state_dict(best[2])
    return model, best[0], best[1]


def run(root=ROOT, version='v1', config=CONFIG):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    base = root / 'data/challenge' / version
    train, tests, atc = load_public(base / 'public')
    drugs = pd.read_csv(base / 'public/drugs.csv', dtype=str, keep_default_na=False)
    drug_ids = list(drugs.drug_id)
    index = {d: i for i, d in enumerate(drug_ids)}
    x_base, vocabulary = node_features(drug_ids, atc, config['atc_lengths'])
    pairs = np.array([[index[a], index[b]] for a, b in zip(train.drug_a_id, train.drug_b_id)])
    labels = train.severity.map(CLASS_INDEX).to_numpy()
    val_mask = stratified_holdout(labels, config['validation_fraction'], np.random.default_rng(config['split_seed']))
    train_mask = ~val_mask

    # Inference graph: every graded training pair (including the validation part) is a message edge.
    all_graded = labels != CLASS_INDEX['none_documented']
    inference_adjacency, inference_degree = normalized_adjacency(pairs[all_graded], len(drug_ids))
    inference_x = with_degree(x_base, inference_degree)
    test_a = torch.tensor([index[d] for d in tests.drug_a_id])
    test_b = torch.tensor([index[d] for d in tests.drug_b_id])

    runs, probabilities, states = [], [], []
    for seed in config['seeds']:
        model, val_score, epoch = train_one(seed, x_base, pairs, labels, train_mask, val_mask, len(drug_ids), config)
        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(inference_x, inference_adjacency, test_a, test_b), dim=1).numpy()
        probabilities.append(probs)
        states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        runs.append({'seed': seed, 'validation_macro_f1': round(val_score, 4), 'best_epoch': epoch})
        print(f'seed {seed}: validation macro-F1 {val_score:.4f} at epoch {epoch}', flush=True)
    predicted = np.mean(probabilities, axis=0).argmax(axis=1)

    out = base / 'reference'
    out.mkdir(exist_ok=True)
    submission = out / 'gnn_graphsage.jsonl'
    with submission.open('w', encoding='utf-8') as handle:
        for pair_id, cls in zip(tests.pair_id, predicted):
            handle.write(json.dumps({'pair_id': pair_id, 'severity': CLASSES[cls]}) + '\n')
    # Reusable artifact for interactive prediction (webapp). The inference graph is rebuilt from train.csv.
    torch.save({'config': config, 'drug_ids': drug_ids, 'vocabulary': vocabulary, 'state_dicts': states,
                'input_dim': int(x_base.shape[1] + 1), 'classes': list(CLASSES), 'release': version,
                'torch_version': str(torch.__version__)}, out / 'gnn_model.pt')
    report = {'config': config, 'feature_vocabulary_size': len(vocabulary), 'nodes': len(drug_ids),
              'message_edges_at_inference': int(all_graded.sum()), 'validation_runs': runs,
              'validation_macro_f1_mean': round(float(np.mean([r['validation_macro_f1'] for r in runs])), 4),
              'validation_macro_f1_sd': round(float(np.std([r['validation_macro_f1'] for r in runs])), 4),
              'torch_version': torch.__version__}
    labels_path = base / 'hidden/test_labels.csv'
    if labels_path.exists():  # organiser-side scoring only; never used for model choices
        report['test'] = evaluate_file(submission, labels_path)
    (root / 'reports/challenge_gnn_reference.json').write_text(json.dumps(report, indent=2) + '\n')
    if 'test' in report:
        p = report['test']['private']
        print(f"private macro-F1 {p['macro_f1']:.4f} 95% CI {p['macro_f1_95ci']}; public {report['test']['public']['macro_f1']:.4f}")
        print('per class:', {c: p['per_class'][c]['f1'] for c in CLASSES})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', default='v1')
    parser.add_argument('--root', default=str(ROOT), help='Project root that holds data/ and reports/')
    args = parser.parse_args()
    run(root=Path(args.root), version=args.version)
