"""Compare a targeted source feature on identical, conflict-clean development roles."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts_b.guarded_state_after_call import guarded_mapping_after_call
from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import FEATURE_NAMES, features

OUT = ROOT / 'experiments/guarded_state_feature_v1'
FEATURE = 'n_functions_checked_mapping_written_after_high_gas_call'


def fit(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=1, class_weight='balanced', max_iter=2000, random_state=42))
    model.fit(x, y)
    return model


def choose_threshold(y, scores):
    choices = []
    for threshold in np.round(np.arange(.10, .901, .05), 2):
        decision = scores >= threshold
        choices.append((balanced_accuracy_score(y, decision),
                        f1_score(y, decision, zero_division=0),
                        -abs(threshold - .5), float(threshold)))
    return max(choices)[-1]


def metrics(y, scores, threshold):
    decision = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, decision, labels=[0, 1]).ravel()
    return {'n': len(y), 'positive': int(y.sum()), 'threshold': threshold,
            'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn),
            'balanced_accuracy': float(balanced_accuracy_score(y, decision)),
            'f1': float(f1_score(y, decision, zero_division=0)),
            'roc_auc': float(roc_auc_score(y, scores)),
            'average_precision': float(average_precision_score(y, scores))}


def main():
    audit = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    feature_path = OUT / 'development_features.csv'
    if fingerprint(feature_path) != audit['features_sha256'] or \
            fingerprint(ROOT / 'data/label_quarantine.csv') != audit['quarantine_sha256']:
        raise ValueError('Feature audit or quarantine changed')
    feature_frame = pd.read_csv(feature_path, dtype={'id': str})
    frame = feature_frame[~feature_frame.quarantined].copy()
    roles = pd.read_csv(ROOT / 'experiments/mixed_source_v1/roles.csv', dtype=str).set_index('id')
    x_base = []
    for row in frame.itertuples(index=False):
        raw = (ROOT / roles.loc[row.id, 'source_path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.source_sha256:
            raise ValueError(f'Source changed: {row.id}')
        x_base.append(features(raw.decode('utf-8', 'replace')))
    x_base = np.stack(x_base)
    x_extra = np.column_stack([x_base, frame.guarded_state_after_call.to_numpy(dtype=float)])
    y = frame.label_reentrance.to_numpy(dtype=int)
    train = frame.role.to_numpy() == 'train'
    cal = frame.role.to_numpy() == 'calibration'
    if train.sum() + cal.sum() != len(frame) or len(set(y[train])) != 2 or len(set(y[cal])) != 2:
        raise ValueError('Invalid conflict-clean roles')
    base = fit(x_base[train], y[train])
    extra = fit(x_extra[train], y[train])
    base_cal = base.predict_proba(x_base[cal])[:, 1]
    extra_cal = extra.predict_proba(x_extra[cal])[:, 1]
    base_threshold = choose_threshold(y[cal], base_cal)
    extra_threshold = choose_threshold(y[cal], extra_cal)
    cal_frame = frame.loc[cal, ['id', 'origin', 'label_reentrance', 'source_sha256']].copy()
    cal_frame['base_score'] = base_cal
    cal_frame['extra_score'] = extra_cal
    cal_frame['base_decision'] = (base_cal >= base_threshold).astype(int)
    cal_frame['extra_decision'] = (extra_cal >= extra_threshold).astype(int)
    cal_path = OUT / 'calibration_predictions.csv'
    cal_frame.to_csv(cal_path, index=False, lineterminator='\n', float_format='%.10f')
    joblib.dump({'model': base, 'threshold': base_threshold, 'features': FEATURE_NAMES},
                OUT / 'clean_base.joblib')
    joblib.dump({'model': extra, 'threshold': extra_threshold,
                 'features': FEATURE_NAMES + [FEATURE]}, OUT / 'guarded_candidate.joblib')
    sereum = pd.read_csv(ROOT / 'experiments/sereum_attacks_v1/attacked_source_inventory.csv', dtype=str)
    hodl = sereum.loc[sereum.address == '0x4a8d3a662e0fd6a8bd39ed0f91e4c1b729c81a38'].iloc[0]
    raw = (ROOT / '.tools/sereum/sources' / (hodl.address + '.sol')).read_bytes()
    if hashlib.sha256(raw).hexdigest() != hodl.source_sha256:
        raise ValueError('HODLWallet source changed')
    vector = features(raw.decode('utf-8', 'replace'))
    guarded = len(guarded_mapping_after_call(raw))
    report = {
        'development_features_sha256': audit['features_sha256'],
        'quarantine_sha256': audit['quarantine_sha256'],
        'calibration_predictions_sha256': fingerprint(cal_path),
        'clean_base_sha256': fingerprint(OUT / 'clean_base.joblib'),
        'guarded_candidate_sha256': fingerprint(OUT / 'guarded_candidate.joblib'),
        'train_n': int(train.sum()), 'calibration_n': int(cal.sum()),
        'base': metrics(y[cal], base_cal, base_threshold),
        'guarded_candidate': metrics(y[cal], extra_cal, extra_threshold),
        'calibration_by_origin': {
            origin: {
                'base': metrics(group.label_reentrance.to_numpy(dtype=int),
                                group.base_score.to_numpy(), base_threshold),
                'candidate': metrics(group.label_reentrance.to_numpy(dtype=int),
                                     group.extra_score.to_numpy(), extra_threshold),
            }
            for origin, group in cal_frame.groupby('origin')
            if group.label_reentrance.nunique() == 2
        },
        'hodlwallet_diagnostic': {
            'source_sha256': hodl.source_sha256, 'extra_feature': guarded,
            'clean_base_score': float(base.predict_proba(vector[None, :])[0, 1]),
            'guarded_candidate_score': float(extra.predict_proba(
                np.r_[vector, guarded][None, :])[0, 1]),
        },
        'interpretation': 'Feature and thresholds were evaluated on already inspected development; HODLWallet was studied before feature design. No blind confirmation or promotion.',
    }
    save_json(OUT / 'comparison.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
