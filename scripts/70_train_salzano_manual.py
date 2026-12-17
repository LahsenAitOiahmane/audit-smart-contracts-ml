"""Fit one manual-label source candidate without opening held-out annotations."""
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
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import FEATURE_NAMES, features

OUT = ROOT / 'experiments/salzano_transfer_v1'
PRIOR = ROOT / 'experiments/mixed_source_v1'


def vector(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Source changed: {path}')
    return features(raw.decode('utf-8', 'replace'))


def estimator():
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1, class_weight='balanced', max_iter=2000, random_state=42))


def main():
    inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    protocol_path = OUT / 'protocol.json'
    if fingerprint(protocol_path) != inventory['protocol_sha256']:
        raise ValueError('Frozen protocol changed')
    manual_path = OUT / 'manual_development.csv'
    held_path = OUT / 'held_out_manifest.csv'
    if fingerprint(manual_path) != inventory['manual_development_sha256'] or \
            fingerprint(held_path) != inventory['held_out_manifest_sha256']:
        raise ValueError('Frozen cohort changed')
    prior_path = PRIOR / 'roles.csv'
    prior_inventory = json.loads((PRIOR / 'inventory.json').read_text(encoding='utf-8'))
    if fingerprint(prior_path) != prior_inventory['roles_sha256']:
        raise ValueError('Prior roles changed')
    manual = pd.read_csv(manual_path, dtype={'id': str}).fillna({'prior_matches': ''})
    replaced = {key for matches in manual.prior_matches for key in matches.split('|') if key}
    prior = pd.read_csv(prior_path, dtype={'id': str})
    prior = prior[~prior.id.isin(replaced)].copy()
    xprior = np.stack([vector(ROOT / row.source_path, row.source_sha256)
                       for row in prior.itertuples(index=False)])
    yprior = prior.label_reentrance.to_numpy(dtype=int)
    xmanual = np.stack([vector(ROOT / row.source_path, row.source_sha256)
                        for row in manual.itertuples(index=False)])
    ymanual = manual.label_reentrance.to_numpy(dtype=int)
    strata = manual.origin.astype(str) + ':' + manual.label_reentrance.astype(str)
    if strata.value_counts().min() < 5:
        raise ValueError('Insufficient manual provenance/label stratum')
    oof = np.full(len(manual), np.nan)
    folds = np.full(len(manual), -1, dtype=int)
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train, cal) in enumerate(split.split(xmanual, strata)):
        model = estimator()
        xfit = np.vstack([xprior, xmanual[train]])
        yfit = np.r_[yprior, ymanual[train]]
        model.fit(xfit, yfit)
        oof[cal] = model.predict_proba(xmanual[cal])[:, 1]
        folds[cal] = fold
    if not np.isfinite(oof).all() or (folds < 0).any():
        raise ValueError('Incomplete manual out-of-fold calibration')
    choices = []
    for threshold in np.round(np.arange(.10, .901, .05), 2):
        decision = oof >= threshold
        choices.append((balanced_accuracy_score(ymanual, decision),
                        f1_score(ymanual, decision, zero_division=0),
                        -abs(threshold - .5), float(threshold)))
    cal_ba, cal_f1, _, threshold = max(choices)
    final = estimator()
    final.fit(np.vstack([xprior, xmanual]), np.r_[yprior, ymanual])
    frame = manual[['id', 'origin', 'label_reentrance']].copy()
    frame['fold'] = folds
    frame['oof_score'] = oof
    frame['oof_decision'] = (oof >= threshold).astype(int)
    frame.to_csv(OUT / 'manual_oof.csv', index=False, lineterminator='\n', float_format='%.10f')
    joblib.dump({'model': final, 'threshold': threshold, 'features': FEATURE_NAMES},
                OUT / 'candidate.joblib')
    result = {
        'protocol_sha256': fingerprint(protocol_path),
        'manual_development_sha256': fingerprint(manual_path),
        'held_out_manifest_sha256': fingerprint(held_path),
        'prior_roles_sha256': fingerprint(prior_path),
        'manual_oof_sha256': fingerprint(OUT / 'manual_oof.csv'),
        'candidate_sha256': fingerprint(OUT / 'candidate.joblib'),
        'prior_n': len(prior), 'prior_positives': int(yprior.sum()),
        'manual_n': len(manual), 'manual_positives': int(ymanual.sum()),
        'prior_roles_replaced': len(replaced),
        'threshold': threshold,
        'manual_oof_balanced_accuracy': float(cal_ba),
        'manual_oof_f1': float(cal_f1),
        'manual_oof_auc': float(roc_auc_score(ymanual, oof)),
        'note': 'No held-out annotations opened or scores computed in this step. Threshold uses manual development out-of-fold scores; final refit may shift score calibration.'
    }
    save_json(OUT / 'training.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
