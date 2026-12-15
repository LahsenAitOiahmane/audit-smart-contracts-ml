"""Score frozen call-graph model and both gates on SCRUBD/SD functions."""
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
OUT = ROOT / 'experiments/call_graph_gate_sd_v1'
MODEL = ROOT / 'experiments/call_graph_v1/model.joblib'
COHORT = ROOT / 'experiments/scrubd_functions_v1/sd_cohort.csv'
CD = ROOT / 'experiments/scrubd_functions_v1/cd_cohort.csv'
SOURCES = ROOT / '.tools/scrubd/SCRUBD-SD/data/solidity_codes'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    if fingerprint(MODEL) != protocol['model_sha256'] or fingerprint(COHORT) != protocol['cohort_sha256']:
        raise ValueError('Frozen model or cohort changed')
    cohort = pd.read_csv(COHORT, dtype={'id': str, 'source_file': str})
    cd = pd.read_csv(CD)
    if set(cohort.function_sha256) & set(cd.function_sha256):
        raise ValueError('Exact function overlap with model training corpus')
    if set(cohort.source_sha256) & set(cd.source_sha256):
        raise ValueError('Exact source overlap with model training corpus')
    bundle = joblib.load(MODEL)
    if float(bundle['threshold']) != 0.45:
        raise ValueError('Unexpected frozen model threshold')
    predictions = []
    for filename, group in cohort.groupby('source_file'):
        source = (SOURCES / filename).read_bytes()
        if hashlib.sha256(source).hexdigest() != group.source_sha256.iloc[0]:
            raise ValueError(f'Source changed: {filename}')
        vectors = {(fn.contract, fn.name, fn.start_line): (fn, vector)
                   for fn, vector in feature_rows(source)}
        exposed = {(fn.contract, fn.name, fn.start_line): flag
                   for fn, flag in exposure_rows(source)}
        for _, row in group.iterrows():
            key = (row.contract, row['function'], int(row.start_line))
            fn, vector = vectors[key]
            if hashlib.sha256(fn.code.encode()).hexdigest() != row.function_sha256:
                raise ValueError(f'Function changed: {row.id}')
            score = float(bundle['model'].predict_proba(np.asarray(vector)[None, :])[0, 1])
            original = int(score >= bundle['threshold'])
            predictions.append({'id': row.id, 'source_file': filename,
                                'label_reentrance': int(row.label_reentrance),
                                'score': score, 'original_decision': original,
                                'gate_v2_exposed': int(vector[16] > 0),
                                'gate_v2_decision': int(original and vector[16] > 0),
                                'gate_v3_exposed': int(exposed[key]),
                                'gate_v3_decision': int(original and exposed[key])})
    frame = pd.DataFrame(predictions).sort_values('id')
    if len(frame) != len(cohort) or frame.id.duplicated().any():
        raise ValueError('Incomplete scoring')
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {}
    for name in ('original', 'gate_v2', 'gate_v3'):
        decision = frame[f'{name}_decision'].to_numpy(dtype=int)
        results[name] = BASE.metrics(frame.label_reentrance.to_numpy(dtype=int), decision)
        if name != 'original':
            removed = frame[(frame.original_decision == 1) & (frame[f'{name}_decision'] == 0)]
            results[name]['false_alerts_removed'] = int((removed.label_reentrance == 0).sum())
            results[name]['true_positives_lost'] = int((removed.label_reentrance == 1).sum())
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'model_sha256': fingerprint(MODEL), 'cohort_sha256': fingerprint(COHORT),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'sources': int(cohort.source_file.nunique()), 'functions': len(cohort),
              'results': results, 'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
