"""Validate two completed, independent annotation forms and list disagreements."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.protocols import fingerprint, save_json

OUT = ROOT / 'experiments/annotation_pilot_v1'
LABELS = {'positif', 'negatif', 'incertain'}
FIELDS = ['reviewer_code', 'contract_name', 'label', 'subtype', 'function_lines', 'reason']
IDENTITY = ['source_id', 'source_url', 'source_revision', 'source_sha256']


def read_review(path, reference):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.source_id.duplicated().any() or set(frame.source_id) != set(reference.source_id):
        raise ValueError(f'Unexpected or duplicate source ID: {path}')
    frame = frame.set_index('source_id').loc[reference.source_id].reset_index()
    for field in IDENTITY:
        if field not in frame or not frame[field].equals(reference[field]):
            raise ValueError(f'Source identity changed in {path}: {field}')
    if not set(FIELDS).issubset(frame.columns):
        raise ValueError(f'Missing review columns: {path}')
    if not frame.label.isin(LABELS).all():
        raise ValueError(f'Every label must be positif, negatif or incertain: {path}')
    if (frame.reviewer_code.str.strip() == '').any() or (frame.reason.str.strip() == '').any():
        raise ValueError(f'Reviewer code and reason required for every row: {path}')
    if frame.reviewer_code.str.strip().nunique() != 1:
        raise ValueError(f'One reviewer code required per form: {path}')
    positive = frame.label == 'positif'
    if (frame.loc[positive, 'contract_name'].str.strip() == '').any() or \
            (frame.loc[positive, 'function_lines'].str.strip() == '').any():
        raise ValueError(f'Positive rows need contract and function/lines: {path}')
    return frame


def compare(first, second, reference):
    left = read_review(first, reference)
    right = read_review(second, reference)
    if (left.reviewer_code == right.reviewer_code).any():
        raise ValueError('The two reviewers must use different codes')
    frame = reference[IDENTITY].copy()
    frame['reviewer_1_code'] = left.reviewer_code
    frame['reviewer_1_label'] = left.label
    frame['reviewer_2_code'] = right.reviewer_code
    frame['reviewer_2_label'] = right.label
    frame['agreement'] = left.label == right.label
    frame['needs_adjudication'] = ~frame.agreement | (left.label == 'incertain')
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reviewer-one', type=Path, required=True)
    parser.add_argument('--reviewer-two', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / '.tools/annotation_pilot_v1_review_status')
    args = parser.parse_args()
    inventory = json.loads((OUT / 'queue_inventory.json').read_text(encoding='utf-8'))
    if fingerprint(OUT / 'review_queue.csv') != inventory['review_queue_sha256']:
        raise ValueError('Review queue changed')
    reference = pd.read_csv(OUT / 'review_queue.csv', dtype=str, keep_default_na=False)[IDENTITY]
    frame = compare(args.reviewer_one, args.reviewer_two, reference)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'agreement.csv'
    frame.to_csv(path, index=False, lineterminator='\n')
    report = {'queue_sha256': inventory['review_queue_sha256'],
              'reviewer_one_sha256': fingerprint(args.reviewer_one),
              'reviewer_two_sha256': fingerprint(args.reviewer_two),
              'agreement_sha256': fingerprint(path), 'n': len(frame),
              'labels_equal': int(frame.agreement.sum()),
              'needs_adjudication': int(frame.needs_adjudication.sum()),
              'note': 'Agreement does not establish truth; unresolved or uncertain rows require independent adjudication.'}
    save_json(args.output / 'summary.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
