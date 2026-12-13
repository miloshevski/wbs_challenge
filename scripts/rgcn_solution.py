"""Team solution for the severity challenge: Stefan Velkov's relational GNN (R-GCN), packaged for release v1.

Model (from the `stefan` branch, scripts/train/model.py), reimplemented in plain PyTorch so it needs no
PyTorch Geometric and runs in the same container setup as the reference:
  graph        nodes = ATC codes (levels 1-3, learned embeddings) + drugs.csv drugs
               relations = drug<->ATC hierarchy per level (6, both directions)
                         + one relation per training severity (major, moderate, minor), both directions
  features     drug = mean of its ATC ancestor embeddings
  encoder      2 x RGCN (mean aggregation per relation, root weight, 8 bases), hidden 64, ReLU, dropout 0.3
  decoder      MLP([h_a + h_b, h_a * h_b, |h_a - h_b|]) -> 64 -> 32 -> 4 classes (symmetric)
Changes for the challenge:
  * 4 classes: none_documented added. none_documented pairs are supervision targets, never message edges.
  * Fix: in every optimiser step the supervision pairs are removed from message passing. (On the stefan
    branch build_graph_data also stored all training interaction edges, so excluded pairs leaked back in.)
  * Public files only. ATC level 3 per drug = most frequent among its registry brands (his rule), else
    drugs.csv; a drug without ATC gets a placeholder hierarchy (Z, Z00, Z00Z).
  * 3 seeds, probabilities averaged; validation = stratified 10% of train.csv, early stopping only.
Fixed configuration = his defaults, not tuned on our test or leaderboard. (His tuned settings were searched
on a split of the full database, which contains our hidden test pairs, so they are not used.)

    python -m scripts.rgcn_solution                       # train, write predictions, score if organiser
    python -m scripts.rgcn_solution --data /data --output /output/predictions.jsonl   # container mode
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from scripts.gnn_container import load_release, resolve
from scripts.gnn_reference import stratified_holdout

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('none_documented', 'minor', 'moderate', 'major')
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
GRADED = ('major', 'moderate', 'minor')
CONFIG = {'hidden': 64, 'layers': 2, 'bases': 8, 'dropout': 0.3, 'lr': 5e-3, 'weight_decay': 1e-4,
          'epochs': 200, 'patience': 30, 'min_epochs': 30, 'steps_per_epoch': 5, 'grad_clip': 5.0,
          'validation_fraction': 0.1, 'split_seed': 20261212, 'seeds': [11, 22, 33]}
PLACEHOLDER_ATC = 'Z00Z'


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def drug_atc_level3(drugs, brand_drug, registry=None):
    """Most frequent 4-character ATC prefix among each drug's registry brands; fallback drugs.csv; else placeholder."""
    counts = {}
    if registry is not None:
        codes = dict(zip(registry.brand_id, registry.atc_code))
        for brand, drug in brand_drug.items():
            code = str(codes.get(brand, ''))[:4]
            if len(code) == 4:
                counts.setdefault(drug, Counter())[code] += 1
    result = {}
    for drug, listed in zip(drugs.drug_id, drugs.atc_codes):
        if drug in counts:
            best = max(counts[drug].values())
            result[drug] = min(c for c, n in counts[drug].items() if n == best)
        else:
            first = next((c for c in str(listed).split('|') if len(c) >= 4), '')
            result[drug] = first[:4] or PLACEHOLDER_ATC
    return result


class Graph:
    """Node indexing and static hierarchy edges. ATC nodes come first, then drugs."""

    def __init__(self, drug_ids, atc3):
        self.drug_ids = list(drug_ids)
        ancestors = {d: [atc3[d][0], atc3[d][:3], atc3[d][:4]] for d in self.drug_ids}
        self.atc_codes = sorted({c for codes in ancestors.values() for c in codes})
        atc_index = {c: i for i, c in enumerate(self.atc_codes)}
        self.n_atc = len(self.atc_codes)
        self.drug_index = {d: self.n_atc + i for i, d in enumerate(self.drug_ids)}
        self.n_nodes = self.n_atc + len(self.drug_ids)
        self.ancestors = torch.tensor([[atc_index[c] for c in ancestors[d]] for d in self.drug_ids])
        self.relations = [f'atc_L{level}{suffix}' for level in (1, 2, 3) for suffix in ('', '_rev')]
        self.relations += [f'interaction_{s}' for s in GRADED]
        src, dst, rel = [], [], []
        for i, d in enumerate(self.drug_ids):
            node = self.drug_index[d]
            for level in range(3):
                atc = int(self.ancestors[i, level])
                src += [node, atc]
                dst += [atc, node]
                rel += [2 * level, 2 * level + 1]
        self.hierarchy = (torch.tensor(src), torch.tensor(dst), torch.tensor(rel))

    def edges(self, a, b, severity_codes):
        """Hierarchy edges plus graded pairs (node indices a, b; class codes) as relations, both directions."""
        src, dst, rel = [t.clone() for t in self.hierarchy]
        keep = severity_codes != CLASS_INDEX['none_documented']
        a, b, codes = a[keep], b[keep], severity_codes[keep]
        offset = 6
        rel_of = torch.tensor([0, offset + GRADED.index('minor'), offset + GRADED.index('moderate'),
                               offset + GRADED.index('major')])
        r = rel_of[codes]
        return (torch.cat([src, a, b]), torch.cat([dst, b, a]), torch.cat([rel, r, r]))


class RGCNLayer(nn.Module):
    """Same computation as torch_geometric RGCNConv(aggr='mean', num_bases, root_weight, bias)."""

    def __init__(self, dim, n_relations, n_bases):
        super().__init__()
        self.n_relations = n_relations
        self.basis = nn.Parameter(torch.empty(n_bases, dim, dim))
        self.comp = nn.Parameter(torch.empty(n_relations, n_bases))
        self.root = nn.Parameter(torch.empty(dim, dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        for p in (self.basis, self.comp, self.root):
            nn.init.xavier_uniform_(p)

    def forward(self, x, edges):
        src, dst, rel = edges
        weight = torch.einsum('rb,bio->rio', self.comp, self.basis)
        transformed = torch.einsum('ni,rio->rno', x, weight)  # every node under every relation (small graph)
        messages = transformed[rel, src]
        n = x.shape[0]
        slot = dst * self.n_relations + rel
        summed = torch.zeros(n * self.n_relations, x.shape[1], dtype=x.dtype).index_add(0, slot, messages)
        count = torch.zeros(n * self.n_relations, dtype=x.dtype).index_add(0, slot, torch.ones_like(slot, dtype=x.dtype))
        mean = (summed / count.clamp(min=1).unsqueeze(1)).view(n, self.n_relations, -1).sum(dim=1)
        return mean + x @ self.root + self.bias


class RGCNClassifier(nn.Module):
    def __init__(self, n_atc, n_relations, config):
        super().__init__()
        h = config['hidden']
        self.dropout = config['dropout']
        self.atc_embedding = nn.Embedding(n_atc, h)
        nn.init.xavier_uniform_(self.atc_embedding.weight)
        self.layers = nn.ModuleList(RGCNLayer(h, n_relations, min(config['bases'], n_relations))
                                    for _ in range(config['layers']))
        self.decoder = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Dropout(self.dropout),
                                     nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(self.dropout),
                                     nn.Linear(h // 2, len(CLASSES)))

    def encode(self, graph, edges):
        atc = self.atc_embedding.weight
        x = torch.cat([atc, atc[graph.ancestors].mean(dim=1)])
        for i, layer in enumerate(self.layers):
            x = layer(x, edges)
            if i < len(self.layers) - 1:
                x = F.dropout(F.relu(x), self.dropout, self.training)
        return x

    def forward(self, graph, edges, a, b):
        h = self.encode(graph, edges)
        ha, hb = h[a], h[b]
        return self.decoder(torch.cat([ha + hb, ha * hb, (ha - hb).abs()], dim=1))


def macro_f1(true, pred):
    scores = []
    for c in range(len(CLASSES)):
        tp = int(((pred == c) & (true == c)).sum())
        fp = int(((pred == c) & (true != c)).sum())
        fn = int(((pred != c) & (true == c)).sum())
        if tp + fp + fn:
            scores.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)) if scores else 0.0


def train_one(seed, graph, a, b, y, train_mask, val_mask, config=CONFIG):
    """One seed. Each epoch the training pairs are cut into steps_per_epoch folds; a fold is the target and
    never a message edge in its own step. Early stopping on validation macro-F1 after min_epochs."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    train_idx = np.flatnonzero(train_mask)
    full_edges = graph.edges(a[train_idx], b[train_idx], y[train_idx])
    counts = np.bincount(y[train_idx].numpy(), minlength=len(CLASSES)).astype(np.float32)
    weights = torch.tensor(len(train_idx) / (len(CLASSES) * np.maximum(counts, 1)))
    model = RGCNClassifier(graph.n_atc, len(graph.relations), config)
    optimiser = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    val_idx = np.flatnonzero(val_mask)
    best = (-1.0, 0, None)
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        for fold in np.array_split(rng.permutation(train_idx), config['steps_per_epoch']):
            message = np.setdiff1d(train_idx, fold, assume_unique=True)
            edges = graph.edges(a[message], b[message], y[message])
            loss = F.cross_entropy(model(graph, edges, a[fold], b[fold]), y[fold], weight=weights)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'])
            optimiser.step()
        model.eval()
        with torch.no_grad():
            pred = model(graph, full_edges, a[val_idx], b[val_idx]).argmax(dim=1).numpy()
        score = macro_f1(y[val_idx].numpy(), pred)
        if score > best[0] + 1e-6:
            best = (score, epoch, {k: v.clone() for k, v in model.state_dict().items()})
        elif epoch >= config['min_epochs'] and epoch - best[1] >= config['patience']:
            break
    model.load_state_dict(best[2])
    return model, best[0], best[1]


def ensemble_probabilities(drugs, train, brand_drug, registry, pair_a, pair_b, config=CONFIG, log=print):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    graph = Graph(drugs.drug_id, drug_atc_level3(drugs, brand_drug, registry))
    index = graph.drug_index
    a = torch.tensor([index[d] for d in train.drug_a_id])
    b = torch.tensor([index[d] for d in train.drug_b_id])
    y = torch.tensor(train.severity.map(CLASS_INDEX).to_numpy())
    val_mask = stratified_holdout(y.numpy(), config['validation_fraction'], np.random.default_rng(config['split_seed']))
    inference_edges = graph.edges(a, b, y)  # every training pair (validation part included) as messages
    test_a = torch.tensor([index[d] for d in pair_a])
    test_b = torch.tensor([index[d] for d in pair_b])
    probabilities, runs = [], []
    for seed in config['seeds']:
        model, score, epoch = train_one(seed, graph, a, b, y, ~val_mask, val_mask, config)
        log(f'seed {seed}: validation macro-F1 {score:.4f} (epoch {epoch})')
        runs.append({'seed': seed, 'validation_macro_f1': round(score, 4), 'best_epoch': epoch})
        model.eval()
        with torch.no_grad():
            probabilities.append(torch.softmax(model(graph, inference_edges, test_a, test_b), dim=1).numpy())
    return np.mean(probabilities, axis=0), runs


def predict_release(data, records, config=CONFIG, log=print):
    drugs, brand_drug, names, train = load_release(data)
    registry_path = Path(data) / 'registry.csv'
    registry = pd.read_csv(registry_path, dtype=str, keep_default_na=False) if registry_path.exists() else None
    pair_a = [resolve(r, brand_drug, names, 'a') for r in records]
    pair_b = [resolve(r, brand_drug, names, 'b') for r in records]
    probabilities, runs = ensemble_probabilities(drugs, train, brand_drug, registry, pair_a, pair_b, config, log)
    return [CLASSES[int(row.argmax())] for row in probabilities], runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', help='Public release directory (container mode); default data/challenge/<version>/public')
    parser.add_argument('--input', help='Input JSONL (default: <data>/test_input.jsonl)')
    parser.add_argument('--output', help='Predictions JSONL (default: data/challenge/<version>/solutions/rgcn.jsonl)')
    parser.add_argument('--version', default='v1')
    parser.add_argument('--root', default=str(ROOT), help='Project root holding data/ and reports/')
    args = parser.parse_args(argv)
    root = Path(args.root)
    base = root / 'data/challenge' / args.version
    data = Path(args.data) if args.data else base / 'public'
    input_path = Path(args.input) if args.input else data / 'test_input.jsonl'
    records = [json.loads(line) for line in input_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not records:
        raise SystemExit('Input file has no pairs')
    output = Path(args.output) if args.output else base / 'solutions/rgcn.jsonl'
    log = (lambda message: print(message, file=sys.stderr, flush=True))
    predictions, runs = predict_release(data, records, log=log)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        for record, severity in zip(records, predictions):
            handle.write(json.dumps({'pair_id': record['pair_id'], 'severity': severity}) + '\n')
    log(f'wrote {len(records)} predictions to {output}')
    if args.data:  # container mode: never looks for hidden labels
        return
    report = {'config': CONFIG, 'validation_runs': runs, 'torch_version': torch.__version__,
              'validation_macro_f1_mean': round(float(np.mean([r['validation_macro_f1'] for r in runs])), 4)}
    labels = base / 'hidden/test_labels.csv'
    if labels.exists():  # organiser-side scoring only; never used for model choices
        from scripts.evaluate_submission import evaluate_file
        report['test'] = evaluate_file(output, labels)
        p = report['test']['private']
        log(f"private macro-F1 {p['macro_f1']:.4f} 95% CI {p['macro_f1_95ci']}; "
            f"public {report['test']['public']['macro_f1']:.4f}")
        log('per class: ' + str({c: p['per_class'][c]['f1'] for c in CLASSES}))
    (root / 'reports').mkdir(exist_ok=True)
    (root / 'reports/challenge_rgcn_solution.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
