"""Find one-hop call-before-state-write candidates in the frozen Wild pilot."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.interprocedural_triage import evidence_rows
from scripts_b.protocols import fingerprint, save_json

OUT = ROOT / 'experiments/annotation_pilot_v1'
CACHE = ROOT / '.tools/annotation_pilot_v1_sources'


def main():
    inventory = json.loads((OUT / 'queue_inventory.json').read_text(encoding='utf-8'))
    queue_path = OUT / 'review_queue.csv'
    if fingerprint(queue_path) != inventory['review_queue_sha256']:
        raise ValueError('Frozen review queue changed')
    queue = pd.read_csv(queue_path, dtype=str, keep_default_na=False)
    rows = []
    for item in queue.itertuples(index=False):
        raw = (CACHE / (item.source_id + '.sol')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item.source_sha256:
            raise ValueError(f'Source hash changed: {item.source_id}')
        for evidence in evidence_rows(raw):
            rows.append({'source_id': item.source_id, 'source_sha256': item.source_sha256,
                         **evidence})
    columns = ['source_id', 'source_sha256', 'contract', 'function', 'call_line',
               'call_kind', 'call_target', 'write_line', 'write_kind', 'write_target']
    frame = pd.DataFrame(rows, columns=columns).drop_duplicates()
    path = OUT / 'call_path_candidates.csv'
    frame.to_csv(path, index=False, lineterminator='\n')
    save_json(OUT / 'call_path_inventory.json', {
        'queue_sha256': inventory['review_queue_sha256'],
        'candidates_sha256': fingerprint(path),
        'candidate_pairs': len(frame),
        'sources': int(frame.source_id.nunique()),
        'helper_call_pairs': int((frame.call_kind == 'helper').sum()),
        'helper_write_pairs': int((frame.write_kind == 'helper').sum()),
        'interpretation': 'One-hop lexical path candidates only; no control flow, gas, alias, or exploit proof.',
    })
    print((OUT / 'call_path_inventory.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
