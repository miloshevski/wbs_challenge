"""Score a challenge submission (see docs/challenge_spec.md, Section 9).

    .venv/bin/python -m scripts.evaluate_submission SUBMISSION.jsonl [--labels hidden/test_labels.csv] [--json out.json]

Validation: every test pair_id exactly once, severity one of the four classes (lower case); other keys are
ignored. An invalid submission scores 0 and lists its errors. Scores: macro-F1 on the private part (ranking),
public part and all test pairs, with per-class precision/recall/F1, the confusion matrix and a stratified
bootstrap 95% interval.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ('none_documented', 'minor', 'moderate', 'major')
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = ROOT / 'data/challenge/v1/hidden/test_labels.csv'
BOOTSTRAP = 1000
SEED = 20261212


def load_labels(path=DEFAULT_LABELS):
    labels = pd.read_csv(path, dtype=str)
    if not labels.pair_id.is_unique or not labels.severity.isin(CLASSES).all():
        raise ValueError('Label file is malformed')
    return labels


def load_submission(path, expected_ids):
    """Return ({pair_id: severity}, [errors])."""
    predictions, errors = {}, []
    expected = set(expected_ids)
    lines = Path(path).read_text(encoding='utf-8').splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError:
            errors.append(f'line {number}: not valid JSON')
            continue
        if not isinstance(record, dict):
            errors.append(f'line {number}: not a JSON object')
            continue
        pair_id, severity = record.get('pair_id'), record.get('severity')
        if pair_id not in expected:
            errors.append(f'line {number}: unknown pair_id {pair_id!r}')
        elif pair_id in predictions:
            errors.append(f'line {number}: duplicate pair_id {pair_id!r}')
        elif severity not in CLASSES:
            errors.append(f'line {number}: invalid severity {severity!r} (expected one of {", ".join(CLASSES)})')
        else:
            predictions[pair_id] = severity
        if len(errors) > 50:
            errors.append('too many errors; stopped')
            break
    missing = expected - set(predictions)
    if missing and len(errors) <= 50:
        errors.append(f'{len(missing)} pair_id(s) missing, e.g. {sorted(missing)[:3]}')
    return predictions, errors


def confusion(truth, predicted):
    index = {c: i for i, c in enumerate(CLASSES)}
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    for t, p in zip(truth, predicted):
        matrix[index[t], index[p]] += 1
    return matrix


def per_class(matrix):
    tp = np.diag(matrix).astype(float)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1


def macro_from_matrix(matrix):
    """Mean F1 over classes present in the truth or the predictions (a present, never-predicted class scores 0)."""
    active = (matrix.sum(axis=0) + matrix.sum(axis=1)) > 0
    return float(per_class(matrix)[2][active].mean()) if active.any() else 0.0


def macro_f1_codes(true_codes, pred_codes):
    """Vectorised macro-F1 for integer-coded labels."""
    k = len(CLASSES)
    matrix = np.bincount(true_codes * k + pred_codes, minlength=k * k).reshape(k, k)
    return macro_from_matrix(matrix)


def bootstrap_interval(true_codes, pred_codes, samples=BOOTSTRAP, seed=SEED):
    """Stratified (by true class) bootstrap 95% interval of macro-F1."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(true_codes == c) for c in range(len(CLASSES))]
    scores = np.empty(samples)
    for s in range(samples):
        picked = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups if len(g)])
        scores[s] = macro_f1_codes(true_codes[picked], pred_codes[picked])
    low, high = np.percentile(scores, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def score_subset(truth, predicted, with_interval=True):
    matrix = confusion(truth, predicted)
    precision, recall, f1 = per_class(matrix)
    index = {c: i for i, c in enumerate(CLASSES)}
    true_codes = np.array([index[t] for t in truth])
    pred_codes = np.array([index[p] for p in predicted])
    result = {'pairs': len(truth), 'macro_f1': round(macro_from_matrix(matrix), 4),
              'per_class': {c: {'precision': round(float(precision[i]), 4), 'recall': round(float(recall[i]), 4),
                                'f1': round(float(f1[i]), 4), 'support': int(matrix[i].sum())}
                            for i, c in enumerate(CLASSES)},
              'confusion_matrix': {'rows_true_cols_predicted': list(CLASSES), 'matrix': matrix.tolist()}}
    if with_interval:
        result['macro_f1_95ci'] = bootstrap_interval(true_codes, pred_codes)
    return result


def evaluate(predictions, labels, with_interval=True):
    report = {'valid': True}
    for part in ('private', 'public'):
        subset = labels[labels.leaderboard == part]
        report[part] = score_subset(list(subset.severity), [predictions[p] for p in subset.pair_id], with_interval)
    report['all'] = score_subset(list(labels.severity), [predictions[p] for p in labels.pair_id], with_interval)
    report['ranking_score'] = report['private']['macro_f1']
    return report


def evaluate_file(submission, labels_path=DEFAULT_LABELS, with_interval=True):
    labels = load_labels(labels_path)
    predictions, errors = load_submission(submission, labels.pair_id)
    if errors:
        return {'valid': False, 'ranking_score': 0.0, 'errors': errors}
    return evaluate(predictions, labels, with_interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('submission')
    parser.add_argument('--labels', default=str(DEFAULT_LABELS))
    parser.add_argument('--json', help='Write the full report to this file')
    parser.add_argument('--no-interval', action='store_true', help='Skip the bootstrap interval')
    args = parser.parse_args()
    report = evaluate_file(args.submission, args.labels, not args.no_interval)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + '\n')
    if not report['valid']:
        print('INVALID submission (score 0):')
        print('\n'.join(f'  - {e}' for e in report['errors']))
        raise SystemExit(1)
    for part in ('private', 'public', 'all'):
        r = report[part]
        interval = r.get('macro_f1_95ci')
        print(f"{part:8s} macro-F1 {r['macro_f1']:.4f}" + (f'  95% CI {interval[0]:.4f}–{interval[1]:.4f}' if interval else '')
              + f"  ({r['pairs']} pairs)")
    print('per class (private):', ', '.join(f"{c} {v['f1']:.3f}" for c, v in report['private']['per_class'].items()))


if __name__ == '__main__':
    main()
