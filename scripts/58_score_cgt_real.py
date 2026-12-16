"""Replay frozen call-graph model and exposure gates on clone-filtered CGT."""
import hashlib
import importlib
import json
import subprocess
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
OUT = ROOT / 'experiments/cgt_real_transfer_v1'
CGT = ROOT / '.tools/cgt_upstream'
MODEL = ROOT / 'experiments/call_graph_v1/model.joblib'
CLEAN = OUT / 'clean_manifest.csv'
EXPECTED_MODEL = '1747bd6c8766a82ac61860c77dc1de8e0ed40882db3aac4d86a1318191b55385'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    summary = json.loads((OUT / 'clone_summary.json').read_text(encoding='utf-8'))
    revision = subprocess.check_output(['git', '-C', str(CGT), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != protocol['source_revision']:
        raise ValueError('CGT revision changed')
    if fingerprint(CLEAN) != summary['clean_manifest_sha256'] or fingerprint(MODEL) != EXPECTED_MODEL:
        raise ValueError('Frozen inputs changed')
    bundle = joblib.load(MODEL)
    if float(bundle['threshold']) != 0.45:
        raise ValueError('Frozen threshold changed')
    cohort = pd.read_csv(CLEAN, dtype={'fp_sol': str})
    predictions = []
    for row in cohort.itertuples(index=False):
        source = (CGT / 'source' / (row.fp_sol + '.sol')).read_bytes()
        if hashlib.sha256(source).hexdigest() != row.source_sha256:
            raise ValueError(f'Source changed: {row.fp_sol}')
        vectors = [vector for _, vector in feature_rows(source)]
        if len(vectors) != row.named_functions:
            raise ValueError(f'Function count changed: {row.fp_sol}')
        score = float(np.max(bundle['model'].predict_proba(np.stack(vectors))[:, 1]))
        original = int(score >= bundle['threshold'])
        v2_exposed = any(vector[16] > 0 for vector in vectors)
        v3_exposed = any(flag for _, flag in exposure_rows(source))
        predictions.append({'dataset': row.dataset, 'fp_sol': row.fp_sol,
                            'label_reentrance': int(row.label_reentrance),
                            'score': score, 'original_decision': original,
                            'gate_v2_exposed': int(v2_exposed),
                            'gate_v2_decision': int(original and v2_exposed),
                            'gate_v3_exposed': int(v3_exposed),
                            'gate_v3_decision': int(original and v3_exposed)})
    frame = pd.DataFrame(predictions).sort_values(['dataset', 'fp_sol'])
    if len(frame) != len(cohort) or frame.fp_sol.duplicated().any():
        raise ValueError('Incomplete scoring')
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {}
    for dataset, group in [('all', frame), *frame.groupby('dataset')]:
        y = group.label_reentrance.to_numpy(dtype=int)
        if len(set(y)) != 2:
            raise ValueError(f'One-class cohort: {dataset}')
        results[dataset] = {}
        for name in ('original', 'gate_v2', 'gate_v3'):
            decision = group[f'{name}_decision'].to_numpy(dtype=int)
            metrics = BASE.metrics(y, decision)
            if name != 'original':
                removed = group[(group.original_decision == 1) & (group[f'{name}_decision'] == 0)]
                metrics['false_alerts_removed'] = int((removed.label_reentrance == 0).sum())
                metrics['true_positives_lost'] = int((removed.label_reentrance == 1).sum())
            results[dataset][name] = metrics
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'clean_manifest_sha256': fingerprint(CLEAN),
              'model_sha256': fingerprint(MODEL),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'results': results, 'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
