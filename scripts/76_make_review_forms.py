"""Give two reviewers independent blank forms for the same frozen pilot."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.protocols import fingerprint, save_json

OUT = ROOT / 'experiments/annotation_pilot_v1'
COLUMNS = ['source_id', 'source_url', 'source_revision', 'source_sha256',
           'reviewer_code', 'contract_name', 'label', 'subtype',
           'function_lines', 'reason']


def main():
    inventory = json.loads((OUT / 'queue_inventory.json').read_text(encoding='utf-8'))
    if fingerprint(OUT / 'review_queue.csv') != inventory['review_queue_sha256']:
        raise ValueError('Frozen review queue changed')
    queue = pd.read_csv(OUT / 'review_queue.csv', dtype={'source_id': str})
    if len(queue) != 60 or queue.source_id.duplicated().any():
        raise ValueError('Unexpected pilot size or duplicate ID')
    results = {'queue_sha256': inventory['review_queue_sha256'], 'n': len(queue)}
    for reviewer in (1, 2):
        frame = queue[['source_id', 'source_url', 'source_revision', 'source_sha256']].copy()
        for name in COLUMNS[4:]:
            frame[name] = ''
        frame = frame[COLUMNS].sample(frac=1, random_state=20261217 + reviewer)
        path = OUT / f'reviewer_{reviewer}_blank.csv'
        frame.to_csv(path, index=False, lineterminator='\n')
        results[f'reviewer_{reviewer}_sha256'] = fingerprint(path)
    save_json(OUT / 'review_forms.json', results)
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
