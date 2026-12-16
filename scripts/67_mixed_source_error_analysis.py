"""Post-hoc error analysis of the frozen mixed-source external predictions."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import FEATURE_NAMES, features

OUT = ROOT / 'experiments/mixed_source_v1'


def source_path(dataset, cid):
    if dataset == 'fuerst':
        return ROOT / '.tools/fuerst' / cid
    if dataset == 'rsd':
        return ROOT / '.tools/foscari/benchmarks/RSD/src' / (cid.removeprefix('rsd/') + '.sol')
    return ROOT / '.tools/cgt_upstream/source' / (cid + '.sol')


def family(dataset, cid):
    if dataset == 'fuerst':
        return cid.split('/')[0]
    if dataset == 'rsd':
        return cid.removeprefix('rsd/').split('_')[0]
    return 'eThor/Zeus'


def main():
    report = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    prediction_path = OUT / 'predictions.csv'
    if fingerprint(prediction_path) != report['predictions_sha256']:
        raise ValueError('Frozen predictions changed')
    frame = pd.read_csv(prediction_path, dtype={'id': str})
    records = []
    for row in frame.itertuples(index=False):
        path = source_path(row.dataset, row.id)
        vector = features(path.read_text(encoding='utf-8', errors='replace'))
        record = {'dataset': row.dataset, 'id': row.id,
                  'family': family(row.dataset, row.id),
                  'label_reentrance': int(row.label_reentrance),
                  'decision': int(row.decision),
                  'gate_v2_decision': int(row.gate_v2_decision),
                  'score': float(row.score)}
        record.update({name: int(value) for name, value in zip(FEATURE_NAMES, vector)})
        records.append(record)
    detailed = pd.DataFrame(records)
    detailed.to_csv(OUT / 'error_analysis.csv', index=False, lineterminator='\n')
    summary = {}
    for dataset, group in detailed.groupby('dataset'):
        positives = group[group.label_reentrance == 1]
        missed = positives[positives.decision == 0]
        missed_families = missed.groupby('family').size().sort_values(ascending=False)
        summary[dataset] = {
            'positives': len(positives), 'missed': len(missed),
            'missed_with_no_recognized_external_call': int((missed.n_external_calls == 0).sum()),
            'missed_with_no_recognized_call_then_write': int((missed.n_functions_call_then_write == 0).sum()),
            'missed_with_guard_marker': int((missed.n_guard_markers > 0).sum()),
            'missed_flagged_by_gate_v2': int((missed.gate_v2_decision == 1).sum()),
            'missed_by_family': {str(key): int(value) for key, value in missed_families.items()},
        }
    save_json(OUT / 'error_analysis.json', {
        'predictions_sha256': report['predictions_sha256'],
        'detail_sha256': fingerprint(OUT / 'error_analysis.csv'),
        'summary': summary,
        'interpretation': 'Exploratory post-hoc analysis of reused evaluation cohorts; families contain correlated variants and these labels must not tune the model.'})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
