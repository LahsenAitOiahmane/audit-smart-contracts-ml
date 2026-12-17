"""Score the novel Sereum source candidates without fitting or threshold changes."""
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

OUT = ROOT / 'experiments/sereum_attacks_v1'


def main():
    inventory = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    manifest_path = OUT / 'attacked_source_inventory.csv'
    if fingerprint(manifest_path) != inventory['inventory_sha256']:
        raise ValueError('Sereum source inventory changed')
    model_path = ROOT / 'experiments/mixed_source_v1/model.joblib'
    model_report = json.loads((ROOT / 'experiments/mixed_source_v1/results.json').read_text(encoding='utf-8'))
    if fingerprint(model_path) != model_report['model_sha256']:
        raise ValueError('Baseline model changed')
    model = joblib.load(model_path)
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    selected = manifest[manifest.reason == 'novel_candidate']
    rows = []
    for row in selected.itertuples(index=False):
        raw = (ROOT / '.tools/sereum/sources' / (row.address + '.sol')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.source_sha256:
            raise ValueError(f'Sereum candidate source changed: {row.address}')
        vector = features(raw.decode('utf-8', 'replace'))
        score = float(model['model'].predict_proba(vector[None, :])[0, 1])
        rows.append({'address': row.address, 'name': row.name,
                     'source_sha256': row.source_sha256, 'source_url': row.source_url,
                     'baseline_score': score, 'baseline_threshold': model['threshold'],
                     'baseline_decision': int(score >= model['threshold']),
                     'cohort_role': 'development_candidate'})
    path = OUT / 'novel_attack_screen.csv'
    pd.DataFrame(rows).to_csv(path, index=False, lineterminator='\n', float_format='%.10f')
    save_json(OUT / 'screen.json', {
        'source_inventory_sha256': inventory['inventory_sha256'],
        'baseline_model_sha256': model_report['model_sha256'],
        'screen_sha256': fingerprint(path),
        'source_candidates': len(rows),
        'baseline_detected_sources': sum(row['baseline_decision'] for row in rows),
        'interpretation': 'Descriptive screen on selected, already inspected attack candidates. Not an independent benchmark.',
    })
    print((OUT / 'screen.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
