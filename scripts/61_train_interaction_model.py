"""Fit interaction-aware function model and replay frozen external cohorts."""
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

from scripts_b.interaction_features import EXTRA_NAMES, feature_rows
from scripts_b.protocols import fingerprint, save_json

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/interaction_model_v1'
ROLES = ROOT / 'experiments/scrubd_real_v2/roles.csv'
CD = ROOT / 'experiments/scrubd_functions_v1/cd_cohort.csv'
EXTERNAL = ROOT / 'experiments/source_transfer_v1/cohort.csv'
CGT = ROOT / 'experiments/cgt_real_transfer_v1/clean_manifest.csv'
OLD = ROOT / 'experiments/call_graph_v1/predictions.csv'
CGT_OLD = ROOT / 'experiments/cgt_real_transfer_v1/predictions.csv'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    for path, key in ((ROLES, 'roles_sha256'), (EXTERNAL, 'external_cohort_sha256'),
                      (CGT, 'cgt_clean_manifest_sha256'), (OLD, 'old_predictions_sha256'),
                      (CGT_OLD, 'cgt_predictions_sha256')):
        if fingerprint(path) != protocol[key]:
            raise ValueError(f'Frozen input changed: {path}')
    cohort = pd.read_csv(CD, dtype={'id': str})
    roles = pd.read_csv(ROLES, dtype={'id': str})
    if cohort.id.tolist() != roles.id.tolist():
        raise ValueError('CD cohort and roles differ')
    vectors = [None] * len(cohort)
    for filename, group in cohort.groupby('source_file'):
        source = (ROOT / '.tools/scrubd/SCRUBD-CD/data/solidity_codes' / filename).read_bytes()
        rows = {(fn.contract, fn.name, fn.start_line): vector for fn, vector in feature_rows(source)}
        for index, row in group.iterrows():
            if hashlib.sha256(source).hexdigest() != row.source_sha256:
                raise ValueError(f'Source changed: {filename}')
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
    old = pd.concat([pd.read_csv(OLD, dtype={'id': str}).assign(dataset_key=lambda d: d.dataset),
                     pd.read_csv(CGT_OLD, dtype={'fp_sol': str}).rename(columns={'fp_sol': 'id',
                                                                                  'original_decision': 'decision'}).assign(dataset_key='cgt_real')],
                    ignore_index=True)
    old = old.set_index(['dataset_key', 'id'])
    predictions = []

    def add(dataset, cid, label, score):
        baseline = old.loc[(dataset, cid)]
        if int(baseline.label_reentrance) != int(label):
            raise ValueError(f'Baseline label mismatch: {dataset}/{cid}')
        predictions.append({'dataset': dataset, 'id': cid, 'label_reentrance': int(label),
                            'score': float(score), 'decision': int(score >= threshold),
                            'baseline_decision': int(baseline.decision)})

    for index, score in zip(test, model.predict_proba(x[test])[:, 1]):
        add('scrubd_test', cohort.iloc[index].id, y[index], score)
    external = pd.read_csv(EXTERNAL, dtype={'id': str})
    for row in external.itertuples(index=False):
        path = ((ROOT / '.tools/fuerst' / row.id) if row.dataset == 'fuerst' else
                ROOT / '.tools/foscari/benchmarks/RSD/src' / (row.id.removeprefix('rsd/') + '.sol'))
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != row.source_sha256:
            raise ValueError(f'External source changed: {row.id}')
        values = np.stack([vector for _, vector in feature_rows(source)])
        add(row.dataset, row.id, row.label_reentrance,
            float(np.max(model.predict_proba(values)[:, 1])))
    cgt = pd.read_csv(CGT, dtype={'fp_sol': str})
    for row in cgt.itertuples(index=False):
        source = (ROOT / '.tools/cgt_upstream/source' / (row.fp_sol + '.sol')).read_bytes()
        if hashlib.sha256(source).hexdigest() != row.source_sha256:
            raise ValueError(f'CGT source changed: {row.fp_sol}')
        values = np.stack([vector for _, vector in feature_rows(source)])
        add('cgt_real', row.fp_sol, row.label_reentrance,
            float(np.max(model.predict_proba(values)[:, 1])))
    frame = pd.DataFrame(predictions).sort_values(['dataset', 'id'])
    if frame.duplicated(['dataset', 'id']).any() or len(frame) != len(test) + len(external) + len(cgt):
        raise ValueError('Incomplete evaluation')
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {}
    for dataset, group in frame.groupby('dataset'):
        labels = group.label_reentrance.to_numpy(dtype=int)
        results[dataset] = {'candidate': BASE.metrics(labels, group.decision.to_numpy(dtype=int)),
                            'baseline': BASE.metrics(labels, group.baseline_decision.to_numpy(dtype=int))}
    joblib.dump({'model': model, 'threshold': threshold, 'extra_features': EXTRA_NAMES},
                OUT / 'model.joblib')
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'model_sha256': fingerprint(OUT / 'model.joblib'),
              'threshold': threshold, 'calibration_balanced_accuracy': float(cal_ba),
              'calibration_f1': float(cal_f1), 'results': results,
              'promotion': protocol['promotion'], 'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
