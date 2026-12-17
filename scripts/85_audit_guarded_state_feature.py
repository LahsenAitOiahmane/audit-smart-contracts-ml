"""Measure support for a checked-mapping-after-call feature on development only."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.guarded_state_after_call import guarded_mapping_after_call
from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import features

OUT = ROOT / 'experiments/guarded_state_feature_v1'


def main():
    roles_path = ROOT / 'experiments/mixed_source_v1/roles.csv'
    prior = json.loads((ROOT / 'experiments/mixed_source_v1/inventory.json').read_text(encoding='utf-8'))
    if fingerprint(roles_path) != prior['roles_sha256']:
        raise ValueError('Frozen development roles changed')
    quarantine_path = ROOT / 'data/label_quarantine.csv'
    quarantined = set(pd.read_csv(quarantine_path, dtype=str).source_sha256)
    rows = []
    for row in pd.read_csv(roles_path, dtype=str).itertuples(index=False):
        raw = (ROOT / row.source_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.source_sha256:
            raise ValueError(f'Source hash changed: {row.id}')
        hits = guarded_mapping_after_call(raw)
        lexical = features(raw.decode('utf-8', 'replace'))
        rows.append({'id': row.id, 'origin': row.origin, 'role': row.role,
                     'label_reentrance': row.label_reentrance,
                     'source_sha256': row.source_sha256,
                     'quarantined': row.source_sha256 in quarantined,
                     'guarded_state_after_call': len(hits),
                     'old_mapping_write_after_call': int(lexical[8])})
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    path = OUT / 'development_features.csv'
    frame.to_csv(path, index=False, lineterminator='\n')
    clean = frame[~frame.quarantined]
    counts = clean.groupby(['role', 'label_reentrance']).agg(
        n=('id', 'size'), feature_nonzero=('guarded_state_after_call', lambda col: int(col.gt(0).sum())),
        old_feature_nonzero=('old_mapping_write_after_call', lambda col: int(col.gt(0).sum()))
    ).reset_index()
    count_path = OUT / 'support_counts.csv'
    counts.to_csv(count_path, index=False, lineterminator='\n')
    save_json(OUT / 'inventory.json', {
        'roles_sha256': prior['roles_sha256'],
        'quarantine_sha256': fingerprint(quarantine_path),
        'features_sha256': fingerprint(path), 'support_sha256': fingerprint(count_path),
        'sources': len(frame), 'quarantined': int(frame.quarantined.sum()),
        'feature_nonzero_clean': int(clean.guarded_state_after_call.gt(0).sum()),
        'interpretation': 'Feature support measured on frozen development roles only; no model fit or external scoring.',
    })
    print((OUT / 'inventory.json').read_text(encoding='utf-8'))
    print(counts.to_string(index=False))


if __name__ == '__main__':
    main()
