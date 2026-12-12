"""Fixed baselines for the severity challenge, built from public files only.

Baselines (configurations fixed in advance; never tuned on test or leaderboard data):
  constant_moderate      always 'moderate' (= sample submission)
  constant_none          always 'none_documented'
  stratified_random      random class drawn with training class frequencies
  atc_logistic           multinomial logistic regression on symmetric ATC-pair features + training degree
  atc_profile_logistic   atc_logistic + each drug's training label profile (leave-one-out for training rows)

Writes submissions to data/challenge/<version>/baselines/ and scores them with scripts/evaluate_submission.py,
reporting to reports/challenge_baselines.json and .md.
"""
import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_submission import CLASSES, evaluate_file
from scripts.risk_model import SoftmaxModel

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261212
ATC_LEVEL_LENGTHS = (1, 3, 4, 5, 7)
ANATOMICAL = 'ABCDGHJLMNPRSV'
LETTER_PAIRS = list(combinations_with_replacement(ANATOMICAL, 2))


def load_public(directory):
    train = pd.read_csv(directory / 'train.csv', dtype=str)
    drugs = pd.read_csv(directory / 'drugs.csv', dtype=str, keep_default_na=False)
    brand_to_drug = pd.read_csv(directory / 'brand_to_drug.csv', dtype=str)
    tests = pd.read_json(directory / 'test_input.jsonl', lines=True, dtype=str)
    mapping = dict(zip(brand_to_drug.brand_id, brand_to_drug.drug_id))
    tests['drug_a_id'] = tests.brand_a_id.map(mapping)
    tests['drug_b_id'] = tests.brand_b_id.map(mapping)
    if tests[['drug_a_id', 'drug_b_id']].isna().any().any():
        raise ValueError('Unmapped brand in test input')
    atc = {d: [c for c in codes.split('|') if c] for d, codes in zip(drugs.drug_id, drugs.atc_codes)}
    return train, tests, atc


def shared_depth(codes_a, codes_b):
    depth = 0
    for a in codes_a:
        for b in codes_b:
            for level, length in enumerate(ATC_LEVEL_LENGTHS, 1):
                if len(a) >= length and len(b) >= length and a[:length] == b[:length]:
                    depth = max(depth, level)
    return depth


class PairFeatures:
    """Symmetric pair features; label profiles use leave-one-out counts for training pairs."""

    def __init__(self, train, atc, with_profile):
        self.atc = atc
        self.with_profile = with_profile
        self.degree = Counter(train.drug_a_id) + Counter(train.drug_b_id)
        self.class_counts = defaultdict(lambda: np.zeros(len(CLASSES)))
        index = {c: i for i, c in enumerate(CLASSES)}
        for a, b, severity in zip(train.drug_a_id, train.drug_b_id, train.severity):
            self.class_counts[a][index[severity]] += 1
            self.class_counts[b][index[severity]] += 1
        self.index = index

    def _profile(self, drug, exclude=None):
        counts = self.class_counts[drug].copy()
        if exclude is not None:
            counts[self.index[exclude]] -= 1
        total = counts.sum()
        return counts / total if total > 0 else np.full(len(CLASSES), 1 / len(CLASSES)), total

    def matrix(self, a_ids, b_ids, own_labels=None):
        rows = []
        for k, (a, b) in enumerate(zip(a_ids, b_ids)):
            letters_a = {c[0] for c in self.atc.get(a, []) if c}
            letters_b = {c[0] for c in self.atc.get(b, []) if c}
            letter = np.zeros(len(LETTER_PAIRS))
            for i, (x, y) in enumerate(LETTER_PAIRS):
                if (x in letters_a and y in letters_b) or (y in letters_a and x in letters_b):
                    letter[i] = 1
            depth = np.zeros(len(ATC_LEVEL_LENGTHS) + 1)
            depth[shared_depth(self.atc.get(a, []), self.atc.get(b, []))] = 1
            own = own_labels[k] if own_labels is not None else None
            pa, na = self._profile(a, own)
            pb, nb = self._profile(b, own)
            degrees = [np.log1p(na) + np.log1p(nb), abs(np.log1p(na) - np.log1p(nb))]
            parts = [letter, depth, degrees]
            if self.with_profile:
                parts += [pa + pb, pa * pb]
            rows.append(np.concatenate(parts))
        return np.array(rows)


def logistic_predictions(train, tests, atc, with_profile):
    features = PairFeatures(train, atc, with_profile)
    x_train = features.matrix(train.drug_a_id, train.drug_b_id, list(train.severity))
    y_train = train.severity.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    model = SoftmaxModel(l2=1e-3, epochs=500, learning_rate=0.05, seed=SEED).fit(x_train, y_train, len(CLASSES))
    predicted = model.predict(features.matrix(tests.drug_a_id, tests.drug_b_id))
    return [CLASSES[i] for i in predicted]


def baselines(train, tests, atc):
    rng = np.random.default_rng(SEED)
    frequencies = train.severity.value_counts(normalize=True).reindex(CLASSES).fillna(0).to_numpy()
    return {
        'constant_moderate': ['moderate'] * len(tests),
        'constant_none': ['none_documented'] * len(tests),
        'stratified_random': list(rng.choice(CLASSES, size=len(tests), p=frequencies)),
        'atc_logistic': logistic_predictions(train, tests, atc, with_profile=False),
        'atc_profile_logistic': logistic_predictions(train, tests, atc, with_profile=True),
    }


def run(root=ROOT, version='v1'):
    base = root / 'data/challenge' / version
    train, tests, atc = load_public(base / 'public')
    out = base / 'baselines'
    out.mkdir(exist_ok=True)
    results = {}
    for name, predictions in baselines(train, tests, atc).items():
        path = out / f'{name}.jsonl'
        with path.open('w', encoding='utf-8') as handle:
            for pair_id, severity in zip(tests.pair_id, predictions):
                handle.write(json.dumps({'pair_id': pair_id, 'severity': severity}) + '\n')
        report = evaluate_file(path, base / 'hidden/test_labels.csv')
        results[name] = report
        print(f"{name:22s} private macro-F1 {report['private']['macro_f1']:.4f} "
              f"95% CI {report['private']['macro_f1_95ci']}", flush=True)
    (root / 'reports/challenge_baselines.json').write_text(json.dumps(results, indent=2) + '\n')
    lines = ['# Challenge baselines (release ' + version + ')', '',
             'Fixed configurations, public files only, scored with `scripts/evaluate_submission.py`.', '',
             '| Baseline | Private macro-F1 | 95% CI | Public | none_documented | minor | moderate | major |',
             '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for name, report in results.items():
        p = report['private']
        f1 = {c: p['per_class'][c]['f1'] for c in CLASSES}
        lines.append(f"| {name} | {p['macro_f1']:.4f} | {p['macro_f1_95ci'][0]:.3f}–{p['macro_f1_95ci'][1]:.3f} | "
                     f"{report['public']['macro_f1']:.4f} | " + ' | '.join(f'{f1[c]:.3f}' for c in CLASSES) + ' |')
    lines += ['', 'Per-class columns are private-part F1. The GNN reference must be reported against these.', '']
    (root / 'reports/challenge_baselines.md').write_text('\n'.join(lines))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', default='v1')
    run(version=parser.parse_args().version)
