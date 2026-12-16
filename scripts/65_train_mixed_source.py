"""Fit a mixed-provenance source model on frozen roles and evaluate transfer."""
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import FEATURE_NAMES, features

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/mixed_source_v1'


def vector(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Source changed: {path}')
    return features(raw.decode('utf-8', 'replace'))


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    roles_path = OUT / 'roles.csv'
    if fingerprint(roles_path) != inventory['roles_sha256']:
        raise ValueError('Frozen roles changed')
    external_path = ROOT / 'experiments/source_transfer_v1/cohort.csv'
    cgt_path = ROOT / 'experiments/cgt_real_transfer_v1/clean_manifest.csv'
    gate_path = ROOT / 'experiments/call_graph_gate_v2/predictions.csv'
    cgt_gate_path = ROOT / 'experiments/cgt_real_transfer_v1/predictions.csv'
    for path, key in ((external_path, 'other_test_sha256'), (cgt_path, 'cgt_test_sha256'),
                      (gate_path, 'gate_fuerst_rsd_sha256'),
                      (cgt_gate_path, 'gate_cgt_sha256')):
        if fingerprint(path) != protocol[key]:
            raise ValueError(f'Evaluation input changed: {path}')
    roles = pd.read_csv(roles_path, dtype={'id': str})
    x = np.stack([vector(ROOT / row.source_path, row.source_sha256)
                  for row in roles.itertuples(index=False)])
    y = roles.label_reentrance.to_numpy(dtype=int)
    train = np.flatnonzero(roles.role.to_numpy() == 'train')
    cal = np.flatnonzero(roles.role.to_numpy() == 'calibration')
    if len(train) + len(cal) != len(roles) or len(set(y[train])) != 2 or len(set(y[cal])) != 2:
        raise ValueError('Invalid training/calibration roles')
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight='balanced',
                                                                 max_iter=2000, random_state=42))
    model.fit(x[train], y[train])
    pcal = model.predict_proba(x[cal])[:, 1]
    choices = []
    for threshold in np.round(np.arange(.10, .901, .05), 2):
        decision = pcal >= threshold
        choices.append((balanced_accuracy_score(y[cal], decision),
                        f1_score(y[cal], decision, zero_division=0),
                        -abs(threshold - .5), float(threshold)))
    cal_ba, cal_f1, _, threshold = max(choices)
    gate = pd.read_csv(gate_path, dtype={'id': str}).set_index(['dataset', 'id'])
    cgt_gate = pd.read_csv(cgt_gate_path, dtype={'fp_sol': str}).set_index('fp_sol')
    predictions = []

    def add(dataset, cid, label, path, source_hash, old_decision):
        probability = float(model.predict_proba(vector(path, source_hash)[None, :])[0, 1])
        predictions.append({'dataset': dataset, 'id': cid, 'label_reentrance': int(label),
                            'score': probability, 'decision': int(probability >= threshold),
                            'gate_v2_decision': int(old_decision)})

    for row in pd.read_csv(cgt_path, dtype={'fp_sol': str}).itertuples(index=False):
        old = cgt_gate.loc[row.fp_sol]
        if int(old.label_reentrance) != int(row.label_reentrance):
            raise ValueError(f'CGT label mismatch: {row.fp_sol}')
        add('cgt_real', row.fp_sol, row.label_reentrance,
            ROOT / '.tools/cgt_upstream/source' / (row.fp_sol + '.sol'),
            row.source_sha256, old.gate_v2_decision)
    for row in pd.read_csv(external_path, dtype={'id': str}).itertuples(index=False):
        path = ((ROOT / '.tools/fuerst' / row.id) if row.dataset == 'fuerst' else
                ROOT / '.tools/foscari/benchmarks/RSD/src' / (row.id.removeprefix('rsd/') + '.sol'))
        old = gate.loc[(row.dataset, row.id)]
        if int(old.label_reentrance) != int(row.label_reentrance):
            raise ValueError(f'External label mismatch: {row.id}')
        add(row.dataset, row.id, row.label_reentrance, path, row.source_sha256, old.decision)
    frame = pd.DataFrame(predictions).sort_values(['dataset', 'id'])
    if frame.duplicated(['dataset', 'id']).any() or len(frame) != 68 + 180 + 143:
        raise ValueError('Incomplete evaluation')
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {}
    for dataset, group in frame.groupby('dataset'):
        labels = group.label_reentrance.to_numpy(dtype=int)
        results[dataset] = {'candidate': BASE.metrics(labels, group.decision.to_numpy(dtype=int)),
                            'candidate_auc': float(roc_auc_score(labels, group.score)),
                            'gate_v2': BASE.metrics(labels, group.gate_v2_decision.to_numpy(dtype=int))}
    joblib.dump({'model': model, 'threshold': threshold, 'features': FEATURE_NAMES},
                OUT / 'model.joblib')
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'roles_sha256': fingerprint(roles_path),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'model_sha256': fingerprint(OUT / 'model.joblib'),
              'threshold': threshold, 'calibration_balanced_accuracy': float(cal_ba),
              'calibration_f1': float(cal_f1), 'results': results,
              'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
