"""Score frozen call-graph model and both gates on Foscari aggregated sources."""
import hashlib
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from scripts_b.call_graph_features import feature_rows
from scripts_b.external_exposure import exposure_rows
from scripts_b.protocols import fingerprint, save_json

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/call_graph_gate_aggregated_v1'
MODEL = ROOT / 'experiments/call_graph_v1/model.joblib'
MANIFEST = ROOT / 'experiments/foscari_aggregated_inventory_v1/manifest.csv'
SOURCES = ROOT / '.tools/foscari/benchmarks/aggregated-benchmark/src'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    if fingerprint(MODEL) != protocol['model_sha256'] or fingerprint(MANIFEST) != protocol['manifest_sha256']:
        raise ValueError('Frozen model or manifest changed')
    manifest = pd.read_csv(MANIFEST, dtype={'contract_id': str})
    overlap = set()
    for path in ('experiments/scrubd_functions_v1/cd_cohort.csv',
                 'experiments/scrubd_functions_v1/sd_cohort.csv',
                 'experiments/source_transfer_v1/cohort.csv'):
        overlap.update(pd.read_csv(ROOT / path).source_sha256)
    excluded = manifest.source_sha256.isin(overlap)
    eligible = manifest.loc[~excluded].copy()
    if (eligible.groupby('source_sha256').label_reentrance.nunique() > 1).any():
        raise ValueError('Conflicting labels for identical source')
    duplicate_count = int(eligible.source_sha256.duplicated().sum())
    eligible = eligible.drop_duplicates('source_sha256').sort_values('contract_id')
    bundle = joblib.load(MODEL)
    if float(bundle['threshold']) != 0.45:
        raise ValueError('Unexpected frozen threshold')
    predictions = []
    for row in eligible.itertuples(index=False):
        label_dir = 'reentrant' if row.label_reentrance else 'safe'
        source = (SOURCES / label_dir / (row.contract_id + '.sol')).read_bytes()
        if hashlib.sha256(source).hexdigest() != row.source_sha256:
            raise ValueError(f'Source changed: {row.contract_id}')
        vectors = [vector for _, vector in feature_rows(source)]
        if not vectors:
            raise ValueError(f'No named functions: {row.contract_id}')
        score = float(np.max(bundle['model'].predict_proba(np.stack(vectors))[:, 1]))
        original = int(score >= bundle['threshold'])
        gate_v2 = any(vector[16] > 0 for vector in vectors)
        gate_v3 = any(flag for _, flag in exposure_rows(source))
        predictions.append({'contract_id': row.contract_id, 'origin': row.origin,
                            'label_reentrance': int(row.label_reentrance), 'score': score,
                            'original_decision': original, 'gate_v2_exposed': int(gate_v2),
                            'gate_v2_decision': int(original and gate_v2),
                            'gate_v3_exposed': int(gate_v3),
                            'gate_v3_decision': int(original and gate_v3)})
    frame = pd.DataFrame(predictions).sort_values('contract_id')
    if len(frame) != len(eligible) or frame.contract_id.duplicated().any():
        raise ValueError('Incomplete source scoring')
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {}
    for name in ('original', 'gate_v2', 'gate_v3'):
        results[name] = BASE.metrics(frame.label_reentrance.to_numpy(dtype=int),
                                     frame[f'{name}_decision'].to_numpy(dtype=int))
        if name != 'original':
            removed = frame[(frame.original_decision == 1) & (frame[f'{name}_decision'] == 0)]
            results[name]['false_alerts_removed'] = int((removed.label_reentrance == 0).sum())
            results[name]['true_positives_lost'] = int((removed.label_reentrance == 1).sum())
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'model_sha256': fingerprint(MODEL), 'manifest_sha256': fingerprint(MANIFEST),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'initial_sources': len(manifest), 'exact_overlap_excluded': int(excluded.sum()),
              'duplicate_sources_excluded': duplicate_count, 'evaluated_sources': len(frame),
              'origin_counts': frame.origin.value_counts().to_dict(),
              'results': results, 'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
