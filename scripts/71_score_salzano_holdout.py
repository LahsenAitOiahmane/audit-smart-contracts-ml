"""Score the previously sealed manually labeled real-world cohort exactly once."""
import csv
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
from sklearn.metrics import roc_auc_score

from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import features

METRICS = importlib.import_module('scripts.39_train_scrubd_functions').metrics
OUT = ROOT / 'experiments/salzano_transfer_v1'
UPSTREAM = ROOT / '.tools/salzano'


def predict(model, vector):
    probability = float(model['model'].predict_proba(vector[None, :])[0, 1])
    return probability, int(probability >= model['threshold'])


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    training = json.loads((OUT / 'training.json').read_text(encoding='utf-8'))
    annotations = UPSTREAM / 'csvs/sample_of_interest.csv'
    manifest_path = OUT / 'held_out_manifest.csv'
    if subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip() != protocol['revision']:
        raise ValueError('Replication package changed')
    if fingerprint(annotations) != inventory['annotations_sha256'] or \
            fingerprint(manifest_path) != inventory['held_out_manifest_sha256'] or \
            fingerprint(OUT / 'candidate.joblib') != training['candidate_sha256']:
        raise ValueError('Frozen input changed')
    baseline_path = ROOT / 'experiments/mixed_source_v1/model.joblib'
    baseline_report = json.loads((ROOT / 'experiments/mixed_source_v1/results.json').read_text(encoding='utf-8'))
    if fingerprint(baseline_path) != baseline_report['model_sha256']:
        raise ValueError('Baseline model changed')
    labels = {}
    with annotations.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['label'] != 'smartbugs_results':
                continue
            contract = row['contract']
            if contract in labels:
                raise ValueError(f'Repeated held-out label: {contract}')
            labels[contract] = int('reentrancy' in row['tag'].lower())
    manifest = pd.read_csv(manifest_path, dtype={'id': str})
    selected = manifest[manifest.role == 'held_out'].copy()
    if set(selected.id) - set(labels):
        raise ValueError('Held-out labels incomplete')
    baseline = joblib.load(baseline_path)
    candidate = joblib.load(OUT / 'candidate.joblib')
    records = []
    for row in selected.itertuples(index=False):
        path = ROOT / row.source_path
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.source_sha256:
            raise ValueError(f'Held-out source changed: {row.id}')
        vector = features(raw.decode('utf-8', 'replace'))
        old_score, old_decision = predict(baseline, vector)
        new_score, new_decision = predict(candidate, vector)
        records.append({'id': row.id, 'source_sha256': row.source_sha256,
                        'label_reentrance': labels[row.id],
                        'baseline_score': old_score, 'baseline_decision': old_decision,
                        'candidate_score': new_score, 'candidate_decision': new_decision})
    frame = pd.DataFrame(records).sort_values('id')
    if len(frame) != len(selected) or frame.id.duplicated().any() or frame.label_reentrance.nunique() != 2:
        raise ValueError('Invalid held-out evaluation')
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    y = frame.label_reentrance.to_numpy(dtype=int)
    old = frame.baseline_decision.to_numpy(dtype=int)
    new = frame.candidate_decision.to_numpy(dtype=int)
    old_metrics = METRICS(y, old)
    new_metrics = METRICS(y, new)
    rng = np.random.default_rng(42)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    f1_gain = []
    ba_gain = []
    for _ in range(1000):
        indices = np.r_[rng.choice(pos, len(pos), replace=True),
                        rng.choice(neg, len(neg), replace=True)]
        o, n = METRICS(y[indices], old[indices]), METRICS(y[indices], new[indices])
        f1_gain.append(n['f1'] - o['f1'])
        ba_gain.append(n['balanced_accuracy'] - o['balanced_accuracy'])
    report = {
        'protocol_sha256': fingerprint(OUT / 'protocol.json'),
        'held_out_manifest_sha256': fingerprint(manifest_path),
        'training_sha256': fingerprint(OUT / 'training.json'),
        'baseline_sha256': fingerprint(baseline_path),
        'candidate_sha256': fingerprint(OUT / 'candidate.joblib'),
        'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
        'held_out_n': len(frame), 'positives': int(y.sum()),
        'baseline': {**old_metrics, 'roc_auc': float(roc_auc_score(y, frame.baseline_score))},
        'candidate': {**new_metrics, 'roc_auc': float(roc_auc_score(y, frame.candidate_score))},
        'paired_gain_f1': float(new_metrics['f1'] - old_metrics['f1']),
        'paired_gain_f1_bootstrap_95': [float(x) for x in np.quantile(f1_gain, [.025, .975])],
        'paired_gain_balanced_accuracy': float(new_metrics['balanced_accuracy'] - old_metrics['balanced_accuracy']),
        'paired_gain_balanced_accuracy_bootstrap_95': [float(x) for x in np.quantile(ba_gain, [.025, .975])],
        'limitations': protocol['limitations']
    }
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
