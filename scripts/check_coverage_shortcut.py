"""Check whether a severity split can be solved from DDInter download coverage alone.

    .venv/bin/python -m scripts.check_coverage_shortcut LABELS.csv [--observations ...] [--part private]

LABELS.csv needs `drug_a_id`, `drug_b_id` (DDInter IDs) and `severity`; an optional `leaderboard` column
selects the public/private part. The shortcut predicts `none_documented` when both drugs are
listing-complete (every downloaded record of the drug sits in one ATC-group file) and `moderate`
otherwise. If that beats the best constant prediction, completeness leaks the class: restrict all pairs to
listing-complete drugs (see docs/challenge_spec.md, Section 4.2). Read-only; writes nothing.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.build_interaction_risk import listing_complete_drugs
from scripts.evaluate_submission import CLASSES, score_subset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OBSERVATIONS = ROOT / 'data/processed/ddi_interaction_observations.csv.gz'


def check(labels, complete, margin=0.02):
    truth = list(labels.severity)
    shortcut = ['none_documented' if a in complete and b in complete else 'moderate'
                for a, b in zip(labels.drug_a_id, labels.drug_b_id)]
    result = score_subset(truth, shortcut, with_interval=False)
    constant = max(score_subset(truth, [c] * len(truth), with_interval=False)['macro_f1'] for c in CLASSES)
    graded = labels[labels.severity != 'none_documented']
    both_complete = sum(1 for a, b in zip(graded.drug_a_id, graded.drug_b_id) if a in complete and b in complete)
    return {'pairs': len(labels), 'shortcut_macro_f1': result['macro_f1'],
            'shortcut_per_class_f1': {c: v['f1'] for c, v in result['per_class'].items()},
            'best_constant_macro_f1': round(constant, 4),
            'graded_pairs_with_both_drugs_complete': round(both_complete / max(len(graded), 1), 4),
            'drugs_in_split': len(set(labels.drug_a_id) | set(labels.drug_b_id)),
            'listing_complete_drugs_in_split': len((set(labels.drug_a_id) | set(labels.drug_b_id)) & complete),
            'shortcut_informative': result['macro_f1'] > constant + margin}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('labels')
    parser.add_argument('--observations', default=str(DEFAULT_OBSERVATIONS))
    parser.add_argument('--part', choices=['all', 'public', 'private'], default='all')
    parser.add_argument('--public', help='Public release directory (test_input.jsonl, brand_to_drug.csv) used when the '
                                         'labels file has no drug IDs')
    args = parser.parse_args()
    observations = pd.read_csv(args.observations, dtype=str, usecols=['pair_id', 'source_file', 'DDInterID_A', 'DDInterID_B'])
    labels = pd.read_csv(args.labels, dtype=str)
    if 'drug_a_id' not in labels:
        if not args.public:
            parser.error('labels have no drug_a_id/drug_b_id; pass --public with test_input.jsonl and brand_to_drug.csv')
        public = Path(args.public)
        inputs = pd.read_json(public / 'test_input.jsonl', lines=True, dtype=str)
        brand_drug = dict(pd.read_csv(public / 'brand_to_drug.csv', dtype=str)[['brand_id', 'drug_id']].to_numpy())
        inputs['drug_a_id'] = inputs.brand_a_id.map(brand_drug)
        inputs['drug_b_id'] = inputs.brand_b_id.map(brand_drug)
        labels = labels.merge(inputs[['pair_id', 'drug_a_id', 'drug_b_id']], on='pair_id', how='left')
    if args.part != 'all':
        labels = labels[labels.leaderboard == args.part]
    report = check(labels, listing_complete_drugs(observations))
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if report['shortcut_informative'] else 0)


if __name__ == '__main__':
    main()
