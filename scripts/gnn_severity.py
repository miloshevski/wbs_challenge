"""CPU GraphSAGE severity prediction; fitting never opens test inputs or labels."""
from __future__ import annotations
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    from .gnn_dataset import CLASSES, read_csv, split_pairs
except ImportError:
    from gnn_dataset import CLASSES, read_csv, split_pairs


def score(y, pred):
    matrix = np.zeros((4, 4), dtype=np.int64)
    np.add.at(matrix, (np.asarray(y, dtype=int), np.asarray(pred, dtype=int)), 1)
    tp = matrix.diagonal()
    precision = np.divide(tp, matrix.sum(0), out=np.zeros(4), where=matrix.sum(0) != 0)
    recall = np.divide(tp, matrix.sum(1), out=np.zeros(4), where=matrix.sum(1) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=(precision + recall) != 0)
    return dict(macro_f1=float(f1.mean()), accuracy=float(tp.sum() / max(1, matrix.sum())),
                per_class={c: dict(precision=float(precision[i]), recall=float(recall[i]),
                                   f1=float(f1[i]), support=int(matrix[i].sum()))
                           for i, c in enumerate(CLASSES)},
                confusion_matrix=matrix.tolist(), class_order=list(CLASSES))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def encode_pairs(rows, index):
    pairs = torch.tensor([[index[r['drug_a_id']], index[r['drug_b_id']]] for r in rows], dtype=torch.long)
    labels = torch.tensor([CLASSES.index(r['severity']) for r in rows], dtype=torch.long)
    if len({tuple(sorted(p)) for p in pairs.tolist()}) != len(rows):
        raise ValueError('Duplicate unordered pairs')
    if (pairs[:, 0] == pairs[:, 1]).any():
        raise ValueError('Self pairs are unsupported')
    return pairs, labels


def features_and_graph(drugs, rows):
    index = {r['drug_id']: i for i, r in enumerate(drugs)}
    tokens = [{code[:n] for code in r['atc_codes'].split('|') if code for n in (1, 3, 4, 5)
               if len(code) >= n} for r in drugs]
    vocabulary = {t: i for i, t in enumerate(sorted(set().union(*tokens)))}
    x = torch.zeros((len(drugs), len(vocabulary) + 1))
    for i, ts in enumerate(tokens):
        for t in ts:
            x[i, vocabulary[t]] = 1
    adjacency = torch.zeros((len(drugs), len(drugs)))
    for r in rows:
        if r['severity'] != 'none_documented':
            a, b = index[r['drug_a_id']], index[r['drug_b_id']]
            adjacency[a, b] = adjacency[b, a] = 1
    degree = adjacency.sum(1, keepdim=True)
    x[:, -1:] = torch.log1p(degree)
    adjacency /= degree.clamp_min(1)
    return x, adjacency


class SeverityModel(nn.Module):
    def __init__(self, input_dim, kind='gnn', hidden=64, dropout=.2):
        super().__init__()
        self.kind, self.dropout = kind, dropout
        if kind == 'gnn':
            self.sage1 = nn.Linear(2 * input_dim, hidden)
            self.sage2 = nn.Linear(2 * hidden, hidden)
            self.decoder = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                         nn.Dropout(dropout), nn.Linear(hidden, 4))
        else:
            self.decoder = nn.Linear(2 * input_dim, 4)

    def encode(self, x, adjacency):
        """Return the actual node representations consumed by the decoder."""
        if self.kind == 'gnn':
            x = F.dropout(F.relu(self.sage1(torch.cat((x, adjacency @ x), dim=1))),
                          self.dropout, self.training)
            x = F.relu(self.sage2(torch.cat((x, adjacency @ x), dim=1)))
        else:
            # ATC baseline gets no graph-derived degree feature.
            x = x.clone()
            x[:, -1] = 0
        return x

    def forward(self, x, adjacency, pairs):
        x = self.encode(x, adjacency)
        a, b = x[pairs[:, 0]], x[pairs[:, 1]]
        return self.decoder(torch.cat((a * b, torch.abs(a - b)), dim=1))


def optimize(model, x, graph, pairs, y, epochs, validation=None, patience=30):
    counts = torch.bincount(y, minlength=4).float()
    if (counts == 0).any():
        raise ValueError('Training requires all four classes')
    weights = len(y) / (4 * counts)
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    best_score, best_epoch, stale = -1., 0, 0
    best_state, best_prob = None, None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x, graph, pairs), y, weight=weights)
        loss.backward()
        optimizer.step()
        if validation is not None:
            model.eval()
            vp, vy = validation
            with torch.no_grad():
                probs = model(x, graph, vp).softmax(1).numpy()
            value = score(vy.numpy(), probs.argmax(1))['macro_f1']
            if value > best_score + 1e-8:
                best_score, best_epoch, stale = value, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_prob = probs.copy()
            else:
                stale += 1
            if stale >= patience:
                break
    if validation is not None:
        model.load_state_dict(best_state)
        return best_epoch, best_prob
    return epochs, None


def fit(data, output, seeds=(17, 42, 2026), epochs=200, patience=30, threads=2):
    torch.set_num_threads(threads)
    output.mkdir(parents=True, exist_ok=True)
    drugs = read_csv(data / 'drugs.csv')
    rows = read_csv(data / 'train.csv')
    index = {r['drug_id']: i for i, r in enumerate(drugs)}
    if len(index) != len(drugs):
        raise ValueError('Duplicate drug IDs')
    train, val = split_pairs(rows, .1, 2026)
    x, graph = features_and_graph(drugs, train)
    tp, ty = encode_pairs(train, index)
    vp, vy = encode_pairs(val, index)
    all_pairs, all_y = encode_pairs(rows, index)
    final_x, final_graph = features_and_graph(drugs, rows)
    report = dict(config=dict(seeds=list(seeds), max_epochs=epochs, patience=patience,
                             hidden=64, dropout=.2, learning_rate=.01, validation_seed=2026,
                             validation_fraction=.1, threads=threads),
                  torch_version=str(torch.__version__), numpy_version=np.__version__,
                  training_sha256=hashlib.sha256((data / 'train.csv').read_bytes()).hexdigest(),
                  validation_pairs=len(val), models={})
    checkpoints = []
    for kind in ('gnn', 'atc_linear'):
        probabilities, runs = [], []
        for seed in seeds:
            seed_all(seed)
            model = SeverityModel(x.shape[1], kind)
            best_epoch, prob = optimize(model, x, graph, tp, ty, epochs, (vp, vy), patience)
            probabilities.append(prob)
            runs.append(dict(seed=seed, selected_epoch=best_epoch,
                             validation=score(vy.numpy(), prob.argmax(1))))
            # Retrain on all released training pairs for the selected epoch count.
            seed_all(seed)
            final = SeverityModel(final_x.shape[1], kind)
            optimize(final, final_x, final_graph, all_pairs, all_y, best_epoch)
            checkpoints.append(dict(kind=kind, seed=seed, state=final.state_dict()))
            print(f'{kind} seed={seed} epoch={best_epoch} validation_macro_f1={runs[-1]["validation"]["macro_f1"]:.4f}', flush=True)
        report['models'][kind] = dict(runs=runs, ensemble_validation=score(vy.numpy(), np.mean(probabilities, axis=0).argmax(1)))
    majority = int(torch.bincount(ty).argmax())
    report['models']['majority'] = score(vy.numpy(), np.full(len(vy), majority))
    rng = np.random.default_rng(2026)
    report['models']['stratified_random'] = score(vy.numpy(), rng.choice(4, len(vy), p=torch.bincount(ty, minlength=4).numpy() / len(ty)))
    torch.save(dict(drug_ids=[r['drug_id'] for r in drugs], features=final_x,
                    graph=final_graph, models=checkpoints, classes=list(CLASSES)), output / 'model.pt')
    (output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def predict(data, model_path, inputs, output, kind='gnn'):
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    index = {d: i for i, d in enumerate(checkpoint['drug_ids'])}
    aliases = {}
    for row in read_csv(data / 'brand_to_drug.csv'):
        for key in ('brand_id', 'brand_latin', 'brand_cyrillic'):
            if row.get(key, '').strip():
                aliases.setdefault(row[key].strip().casefold(), set()).add(row['drug_id'])
    def resolve(value):
        matches = aliases.get(value.strip().casefold(), set())
        if len(matches) != 1:
            raise ValueError(f'Unknown or ambiguous brand: {value}')
        return index[next(iter(matches))]
    rows = [json.loads(line) for line in inputs.read_text().splitlines() if line.strip()]
    if not rows or len({r['pair_id'] for r in rows}) != len(rows):
        raise ValueError('Input must have unique pair IDs and at least one pair')
    pairs = torch.tensor([[resolve(r['drug_a']), resolve(r['drug_b'])] for r in rows], dtype=torch.long)
    torch.set_num_threads(2)
    probabilities = []
    for entry in checkpoint['models']:
        if entry['kind'] == kind:
            model = SeverityModel(checkpoint['features'].shape[1], kind)
            model.load_state_dict(entry['state'])
            model.eval()
            with torch.no_grad():
                probabilities.append(model(checkpoint['features'], checkpoint['graph'], pairs).softmax(1).numpy())
    if not probabilities:
        raise ValueError(f'No checkpoint models of kind {kind}')
    pred = np.mean(probabilities, axis=0).argmax(1)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(''.join(json.dumps(dict(pair_id=r['pair_id'], severity=CLASSES[p])) + '\n'
                              for r, p in zip(rows, pred)))


def evaluate(labels_path, predictions_path, output, bootstrap=1000):
    labels = read_csv(labels_path)
    predictions = [json.loads(s) for s in predictions_path.read_text().splitlines() if s.strip()]
    ids = [r['pair_id'] for r in predictions]
    expected = [r['pair_id'] for r in labels]
    if len(set(expected)) != len(expected) or len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise ValueError('Submission must contain every expected pair ID exactly once')
    if any(r['severity'] not in CLASSES for r in predictions):
        raise ValueError('Invalid severity class')
    mapping = {r['pair_id']: CLASSES.index(r['severity']) for r in predictions}
    result = {}
    for part in ('all', 'public', 'private'):
        subset = [r for r in labels if part == 'all' or r['leaderboard'] == part]
        if not subset:
            continue
        y = np.array([CLASSES.index(r['severity']) for r in subset])
        pred = np.array([mapping[r['pair_id']] for r in subset])
        metrics = score(y, pred)
        rng = np.random.default_rng(2026)
        groups = [np.flatnonzero(y == i) for i in range(4)]
        values = []
        for _ in range(bootstrap):
            sample = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups if len(g)])
            values.append(score(y[sample], pred[sample])['macro_f1'])
        if values:
            metrics['macro_f1_ci95'] = np.quantile(values, [.025, .975]).tolist()
        result[part] = metrics
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train')
    train.add_argument('--data', type=Path, default=Path('data/gnn_challenge'))
    train.add_argument('--output', type=Path, default=Path('reports/gnn'))
    train.add_argument('--epochs', type=int, default=200)
    train.add_argument('--seeds', type=int, nargs='+', default=[17, 42, 2026])
    train.add_argument('--patience', type=int, default=30)
    train.add_argument('--threads', type=int, default=2)
    pred = sub.add_parser('predict')
    pred.add_argument('--data', type=Path, default=Path('data/gnn_challenge'))
    pred.add_argument('--model', type=Path, default=Path('reports/gnn/model.pt'))
    pred.add_argument('--input', type=Path, default=Path('data/gnn_challenge/test_input.jsonl'))
    pred.add_argument('--output', type=Path, default=Path('reports/gnn/submission.jsonl'))
    pred.add_argument('--kind', choices=('gnn', 'atc_linear'), default='gnn')
    ev = sub.add_parser('evaluate')
    ev.add_argument('--labels', type=Path, default=Path('data/gnn_challenge/test_labels.csv'))
    ev.add_argument('--predictions', type=Path, default=Path('reports/gnn/submission.jsonl'))
    ev.add_argument('--output', type=Path, default=Path('reports/gnn/test_metrics.json'))
    ev.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    if args.command == 'train':
        if args.epochs < 1 or args.patience < 1 or args.threads < 1:
            parser.error('epochs, patience and threads must be positive')
        fit(args.data, args.output, seeds=tuple(args.seeds), epochs=args.epochs, patience=args.patience, threads=args.threads)
    elif args.command == 'predict':
        predict(args.data, args.model, args.input, args.output, args.kind)
    else:
        if args.bootstrap < 0:
            parser.error('bootstrap must be non-negative')
        print(json.dumps(evaluate(args.labels, args.predictions, args.output, args.bootstrap), indent=2))


if __name__ == '__main__':
    main()
