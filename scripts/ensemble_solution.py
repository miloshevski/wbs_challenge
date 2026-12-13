"""Challenge reference solution: GraphSAGE + R-GCN probability ensemble (docs/challenge_spec.md §8).

Averages the class probabilities of two GNNs, each already a 3-seed ensemble:
  * GraphSAGE (scripts/gnn_reference.py): untyped interaction edges, multi-hot ATC + degree features
  * R-GCN (scripts/rgcn_solution.py, model by Stefan Velkov): severity-typed edges, ATC hierarchy nodes
Selected on the train-only validation split (macro-F1: GraphSAGE 0.7233, R-GCN 0.7494, ensemble 0.7645),
before its test score was computed. Public files only, no network, deterministic.

    python -m scripts.ensemble_solution                     # train, write predictions, score if organiser
    python -m scripts.ensemble_solution --data /data --output /output/predictions.jsonl   # container mode
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts import gnn_container, rgcn_solution
from scripts.gnn_container import load_release, resolve

ROOT = Path(__file__).resolve().parents[1]
CLASSES = rgcn_solution.CLASSES
assert CLASSES == gnn_container.CLASSES


def predict_release(data, records, log=print):
    drugs, brand_drug, names, train = load_release(data)
    registry_path = Path(data) / 'registry.csv'
    registry = pd.read_csv(registry_path, dtype=str, keep_default_na=False) if registry_path.exists() else None
    pair_a = [resolve(r, brand_drug, names, 'a') for r in records]
    pair_b = [resolve(r, brand_drug, names, 'b') for r in records]
    log('GraphSAGE (3 seeds)')
    sage = gnn_container.ensemble_probabilities(drugs, train, pair_a, pair_b)
    log('R-GCN (3 seeds)')
    rgcn, runs = rgcn_solution.ensemble_probabilities(drugs, train, brand_drug, registry, pair_a, pair_b, log=log)
    probabilities = (sage + rgcn) / 2
    return [CLASSES[int(row.argmax())] for row in probabilities], runs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', help='Public release directory (container mode); default data/challenge/<version>/public')
    parser.add_argument('--input', help='Input JSONL (default: <data>/test_input.jsonl)')
    parser.add_argument('--output', help='Predictions JSONL (default: data/challenge/<version>/reference/ensemble.jsonl)')
    parser.add_argument('--version', default='v1')
    parser.add_argument('--root', default=str(ROOT), help='Project root holding data/ and reports/')
    args = parser.parse_args(argv)
    base = Path(args.root) / 'data/challenge' / args.version
    data = Path(args.data) if args.data else base / 'public'
    input_path = Path(args.input) if args.input else data / 'test_input.jsonl'
    records = [json.loads(line) for line in input_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not records:
        raise SystemExit('Input file has no pairs')
    output = Path(args.output) if args.output else base / 'reference/ensemble.jsonl'
    log = (lambda message: print(message, file=sys.stderr, flush=True))
    predictions, runs = predict_release(data, records, log=log)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        for record, severity in zip(records, predictions):
            handle.write(json.dumps({'pair_id': record['pair_id'], 'severity': severity}) + '\n')
    log(f'wrote {len(records)} predictions to {output}')
    if args.data:  # container mode: never looks for hidden labels
        return
    report = {'members': ['graphsage (scripts/gnn_reference.py)', 'rgcn (scripts/rgcn_solution.py)'],
              'rgcn_validation_runs': runs, 'torch_version': torch.__version__}
    labels = base / 'hidden/test_labels.csv'
    if labels.exists():  # organiser-side scoring only; never used for model choices
        from scripts.evaluate_submission import evaluate_file
        report['test'] = evaluate_file(output, labels)
        p = report['test']['private']
        log(f"private macro-F1 {p['macro_f1']:.4f} 95% CI {p['macro_f1_95ci']}; "
            f"public {report['test']['public']['macro_f1']:.4f}")
    reports = Path(args.root) / 'reports'
    reports.mkdir(exist_ok=True)
    (reports / 'challenge_ensemble_reference.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
