"""One exploratory source-level interaction candidate on frozen mixed roles."""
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
from scripts_b.source_interaction import FEATURE_NAMES, source_features

METRICS = importlib.import_module('scripts.39_train_scrubd_functions').metrics
BASE = ROOT / 'experiments/mixed_source_v1'
OUT = ROOT / 'experiments/source_interaction_v1'


def vector(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Source changed: {path}')
    return source_features(raw)


def main():
    roles_path = BASE / 'roles.csv'
    inventory = json.loads((BASE / 'inventory.json').read_text(encoding='utf-8'))
    old = json.loads((BASE / 'results.json').read_text(encoding='utf-8'))
    if fingerprint(roles_path) != inventory['roles_sha256'] or old['roles_sha256'] != inventory['roles_sha256']:
        raise ValueError('Development roles changed')
    prior_path = BASE / 'predictions.csv'
    if fingerprint(prior_path) != old['predictions_sha256']:
        raise ValueError('Prior predictions changed')
    roles = pd.read_csv(roles_path, dtype={'id': str})
    x = np.stack([vector(ROOT / row.source_path, row.source_sha256)
                  for row in roles.itertuples(index=False)])
    y = roles.label_reentrance.to_numpy(dtype=int)
    train = np.flatnonzero(roles.role.to_numpy() == 'train')
    cal = np.flatnonzero(roles.role.to_numpy() == 'calibration')
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=1, class_weight='balanced', max_iter=2000, random_state=42))
    model.fit(x[train], y[train])
    pcal = model.predict_proba(x[cal])[:, 1]
    choices = []
    for threshold in np.round(np.arange(.10, .901, .05), 2):
        decision = pcal >= threshold
        choices.append((balanced_accuracy_score(y[cal], decision),
                        f1_score(y[cal], decision, zero_division=0),
                        -abs(threshold - .5), float(threshold)))
    cal_ba, cal_f1, _, threshold = max(choices)
    external = pd.read_csv(ROOT / 'experiments/source_transfer_v1/cohort.csv', dtype={'id': str})
    cgt = pd.read_csv(ROOT / 'experiments/cgt_real_transfer_v1/clean_manifest.csv', dtype={'fp_sol': str})
    sources = {}
    for row in cgt.itertuples(index=False):
        sources[('cgt_real', row.fp_sol)] = (ROOT / '.tools/cgt_upstream/source' /
                                             (row.fp_sol + '.sol'), row.source_sha256)
    for row in external.itertuples(index=False):
        path = ((ROOT / '.tools/fuerst' / row.id) if row.dataset == 'fuerst' else
                ROOT / '.tools/foscari/benchmarks/RSD/src' / (row.id.removeprefix('rsd/') + '.sol'))
        sources[(row.dataset, row.id)] = (path, row.source_sha256)
    prior = pd.read_csv(prior_path, dtype={'id': str})
    if len(prior) != len(sources) or set(zip(prior.dataset, prior.id)) != set(sources):
        raise ValueError('Evaluation rows changed')
    probabilities = []
    for row in prior.itertuples(index=False):
        path, expected = sources[(row.dataset, row.id)]
        probabilities.append(float(model.predict_proba(vector(path, expected)[None, :])[0, 1]))
    frame = prior.copy()
    frame['interaction_score'] = probabilities
    frame['interaction_decision'] = (frame.interaction_score >= threshold).astype(int)
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {}
    for dataset, group in frame.groupby('dataset'):
        labels = group.label_reentrance.to_numpy(dtype=int)
        results[dataset] = {
            'candidate': METRICS(labels, group.interaction_decision.to_numpy(dtype=int)),
            'candidate_auc': float(roc_auc_score(labels, group.interaction_score)),
            'mixed_source_v1': METRICS(labels, group.decision.to_numpy(dtype=int)),
            'gate_v2': METRICS(labels, group.gate_v2_decision.to_numpy(dtype=int)),
        }
    joblib.dump({'model': model, 'threshold': threshold, 'features': FEATURE_NAMES},
                OUT / 'model.joblib')
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'roles_sha256': fingerprint(roles_path),
              'prior_predictions_sha256': fingerprint(prior_path),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'model_sha256': fingerprint(OUT / 'model.joblib'),
              'threshold': threshold, 'calibration_balanced_accuracy': float(cal_ba),
              'calibration_f1': float(cal_f1), 'results': results,
              'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
