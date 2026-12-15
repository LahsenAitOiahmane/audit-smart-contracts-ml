"""Fit local call graph features and score existing source cohorts."""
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
from sklearn.metrics import balanced_accuracy_score, f1_score

from scripts_b.call_graph_features import EXTRA_NAMES, feature_rows
from scripts_b.protocols import fingerprint, save_json

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/call_graph_v1'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    roles_file = ROOT / 'experiments/scrubd_real_v2/roles.csv'
    if fingerprint(roles_file) != protocol['roles_sha256']:
        raise ValueError('Roles changed')
    cohort = pd.read_csv(ROOT / 'experiments/scrubd_functions_v1/cd_cohort.csv', dtype={'id': str})
    roles = pd.read_csv(roles_file, dtype={'id': str})
    if cohort.id.tolist() != roles.id.tolist():
        raise ValueError('Cohort changed')
    vectors = [None] * len(cohort)
    for filename, group in cohort.groupby('source_file'):
        source = (ROOT / '.tools/scrubd/SCRUBD-CD/data/solidity_codes' / filename).read_bytes()
        rows = {(fn.contract, fn.name, fn.start_line): vector for fn, vector in feature_rows(source)}
        for index, row in group.iterrows():
            if hashlib.sha256(source).hexdigest() != row.source_sha256:
                raise ValueError('Source changed')
            vectors[index] = rows[(row.contract, row['function'], int(row.start_line))]
    x = np.stack(vectors)
    y = cohort.label_reentrance.to_numpy(dtype=int)
    train, cal, test = (np.flatnonzero(roles.role.to_numpy() == role)
                        for role in ('train', 'calibration', 'test'))
    model = BASE.model_for('structural')
    model.fit(x[train], y[train])
    pcal = model.predict_proba(x[cal])[:, 1]
    choices = []
    for threshold in np.round(np.arange(.10, .901, .05), 2):
        decision = pcal >= threshold
        choices.append((balanced_accuracy_score(y[cal], decision),
                        f1_score(y[cal], decision, zero_division=0),
                        -abs(threshold - .5), float(threshold)))
    cal_ba, cal_f1, _, threshold = max(choices)
    model.fit(x[np.r_[train, cal]], y[np.r_[train, cal]])
    predictions = []
    for index, p in zip(test, model.predict_proba(x[test])[:, 1]):
        predictions.append({'dataset': 'scrubd_test', 'id': cohort.iloc[index].id,
                            'label_reentrance': int(y[index]), 'score': float(p),
                            'decision': int(p >= threshold)})
    external = pd.read_csv(ROOT / 'experiments/source_transfer_v1/cohort.csv', dtype={'id': str})
    for row in external.itertuples(index=False):
        path = ((ROOT / '.tools/fuerst' / row.id) if row.dataset == 'fuerst' else
                ROOT / '.tools/foscari/benchmarks/RSD/src' / (row.id.removeprefix('rsd/') + '.sol'))
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != row.source_sha256:
            raise ValueError(f'Source changed: {row.id}')
        z = np.stack([vector for _, vector in feature_rows(source)])
        p = float(np.max(model.predict_proba(z)[:, 1]))
        predictions.append({'dataset': row.dataset, 'id': row.id,
                            'label_reentrance': int(row.label_reentrance), 'score': p,
                            'decision': int(p >= threshold)})
    frame = pd.DataFrame(predictions)
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {name: BASE.metrics(part.label_reentrance.to_numpy(dtype=int),
                                  part.decision.to_numpy(dtype=int))
               for name, part in frame.groupby('dataset')}
    joblib.dump({'model': model, 'threshold': threshold, 'extra_features': EXTRA_NAMES},
                OUT / 'model.joblib')
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'threshold': threshold, 'calibration_balanced_accuracy': float(cal_ba),
              'calibration_f1': float(cal_f1), 'results': results,
              'limitations': protocol['limitations'], 'promotion': protocol['promotion']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
