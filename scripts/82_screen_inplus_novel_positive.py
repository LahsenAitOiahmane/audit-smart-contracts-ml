"""Score only the novel InPlus positive families as development diagnostics."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd

from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import features

OUT = ROOT / 'experiments/inplus_reentrancy_v1'


def main():
    audit_path = OUT / 'positive_novelty_audit.csv'
    inventory = json.loads((OUT / 'positive_novelty_inventory.json').read_text(encoding='utf-8'))
    if fingerprint(audit_path) != inventory['audit_sha256']:
        raise ValueError('Positive novelty audit changed')
    model_path = ROOT / 'experiments/mixed_source_v1/model.joblib'
    model_report = json.loads((ROOT / 'experiments/mixed_source_v1/results.json').read_text(encoding='utf-8'))
    if fingerprint(model_path) != model_report['model_sha256']:
        raise ValueError('Baseline model changed')
    model = joblib.load(model_path)
    audit = pd.read_csv(audit_path, dtype=str, keep_default_na=False)
    eligible = audit[audit.eligible_new_family == 'True']
    representatives = eligible[eligible.address == eligible.family_representative]
    rows = []
    for row in representatives.itertuples(index=False):
        raw = (ROOT / '.tools/inplus/sources' / (row.address + '.sol')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.source_sha256:
            raise ValueError(f'Source hash changed: {row.address}')
        vector = features(raw.decode('utf-8', 'replace'))
        score = float(model['model'].predict_proba(vector[None, :])[0, 1])
        rows.append({'address': row.address, 'source_sha256': row.source_sha256,
                     'family_size': row.family_size, 'source_label': 1,
                     'baseline_score': score,
                     'baseline_decision': int(score >= model['threshold']),
                     'baseline_threshold': model['threshold'],
                     'review_status': 'manual_source_review_required'})
    path = OUT / 'novel_positive_screen.csv'
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator='\n', float_format='%.10f')
    save_json(OUT / 'novel_positive_screen.json', {
        'novelty_audit_sha256': inventory['audit_sha256'],
        'baseline_model_sha256': model_report['model_sha256'],
        'screen_sha256': fingerprint(path),
        'families': len(rows),
        'baseline_detected_families': sum(row['baseline_decision'] for row in rows),
        'interpretation': 'Previously examined manually flagged positives; descriptive development screen only, not independent evaluation.',
    })
    print((OUT / 'novel_positive_screen.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
