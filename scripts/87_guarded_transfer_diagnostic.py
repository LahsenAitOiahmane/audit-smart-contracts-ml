"""Replay two development-fitted models on the already opened Salzano real cohort."""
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
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)

from scripts_b.guarded_state_after_call import guarded_mapping_after_call
from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import features

METRICS = importlib.import_module('scripts.86_compare_guarded_feature').metrics
OUT = ROOT / 'experiments/guarded_state_feature_v1'
SALZANO = ROOT / 'experiments/salzano_transfer_v1'


def main():
    comparison = json.loads((OUT / 'comparison.json').read_text(encoding='utf-8'))
    models = []
    for name, key in [('clean_base', 'clean_base_sha256'),
                      ('guarded_candidate', 'guarded_candidate_sha256')]:
        path = OUT / (name + '.joblib')
        if fingerprint(path) != comparison[key]:
            raise ValueError(f'Frozen model changed: {name}')
        models.append(joblib.load(path))
    prior = json.loads((SALZANO / 'results.json').read_text(encoding='utf-8'))
    manifest_path = SALZANO / 'held_out_manifest.csv'
    labels_path = SALZANO / 'predictions.csv'
    if fingerprint(manifest_path) != prior['held_out_manifest_sha256'] or \
            fingerprint(labels_path) != prior['predictions_sha256']:
        raise ValueError('Previously opened Salzano cohort changed')
    manifest = pd.read_csv(manifest_path, dtype=str)
    selected = manifest[manifest.role == 'held_out']
    labels = pd.read_csv(labels_path, dtype={'id': str}).set_index('id')
    if len(selected) != 1126 or set(selected.id) != set(labels.index):
        raise ValueError('Salzano cohort mismatch')
    rows = []
    for row in selected.itertuples(index=False):
        raw = (ROOT / row.source_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.source_sha256:
            raise ValueError(f'Source changed: {row.id}')
        vector = features(raw.decode('utf-8', 'replace'))
        guarded = len(guarded_mapping_after_call(raw))
        base_score = float(models[0]['model'].predict_proba(vector[None, :])[0, 1])
        new_score = float(models[1]['model'].predict_proba(
            np.r_[vector, guarded][None, :])[0, 1])
        rows.append({'id': row.id, 'source_sha256': row.source_sha256,
                     'label_reentrance': int(labels.loc[row.id, 'label_reentrance']),
                     'guarded_state_after_call': guarded,
                     'clean_base_score': base_score,
                     'clean_base_decision': int(base_score >= models[0]['threshold']),
                     'guarded_candidate_score': new_score,
                     'guarded_candidate_decision': int(new_score >= models[1]['threshold'])})
    frame = pd.DataFrame(rows).sort_values('id')
    path = OUT / 'salzano_transfer_predictions.csv'
    frame.to_csv(path, index=False, lineterminator='\n', float_format='%.10f')
    y = frame.label_reentrance.to_numpy(dtype=int)
    base_score = frame.clean_base_score.to_numpy()
    extra_score = frame.guarded_candidate_score.to_numpy()
    base_decision = base_score >= models[0]['threshold']
    extra_decision = extra_score >= models[1]['threshold']
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    rng = np.random.default_rng(20261217)
    deltas = {'f1': [], 'balanced_accuracy': [], 'roc_auc': [], 'average_precision': []}
    for _ in range(1000):
        sample = np.r_[rng.choice(positive, len(positive), replace=True),
                       rng.choice(negative, len(negative), replace=True)]
        labels = y[sample]
        deltas['f1'].append(f1_score(labels, extra_decision[sample]) -
                            f1_score(labels, base_decision[sample]))
        deltas['balanced_accuracy'].append(
            balanced_accuracy_score(labels, extra_decision[sample]) -
            balanced_accuracy_score(labels, base_decision[sample]))
        deltas['roc_auc'].append(roc_auc_score(labels, extra_score[sample]) -
                                 roc_auc_score(labels, base_score[sample]))
        deltas['average_precision'].append(
            average_precision_score(labels, extra_score[sample]) -
            average_precision_score(labels, base_score[sample]))
    report = {
        'comparison_sha256': fingerprint(OUT / 'comparison.json'),
        'salzano_manifest_sha256': prior['held_out_manifest_sha256'],
        'salzano_prior_predictions_sha256': prior['predictions_sha256'],
        'predictions_sha256': fingerprint(path),
        'clean_base': METRICS(y, frame.clean_base_score.to_numpy(), models[0]['threshold']),
        'guarded_candidate': METRICS(y, frame.guarded_candidate_score.to_numpy(),
                                     models[1]['threshold']),
        'same_threshold_diagnostic': {
            'base_at_0_50': METRICS(y, base_score, .50),
            'candidate_at_0_70': METRICS(y, extra_score, .70),
        },
        'paired_gain_bootstrap_95': {name: [float(v) for v in np.quantile(values, [.025, .975])]
                                      for name, values in deltas.items()},
        'sources_with_feature': int(frame.guarded_state_after_call.gt(0).sum()),
        'positive_sources_with_feature': int(frame.loc[frame.label_reentrance == 1,
                                                       'guarded_state_after_call'].gt(0).sum()),
        'interpretation': 'Reused real-world benchmark already inspected in prior work; diagnostic only, not a blind confirmation.',
    }
    save_json(OUT / 'salzano_transfer.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
