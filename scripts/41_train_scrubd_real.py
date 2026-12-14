"""Train on real SCRUBD functions with frozen clone-disjoint roles."""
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
from sklearn.metrics import balanced_accuracy_score, f1_score

from scripts_b.protocols import fingerprint, save_json

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OLD = ROOT / 'experiments/scrubd_functions_v1'
OUT = ROOT / 'experiments/scrubd_real_v2'
SOURCE = ROOT / '.tools/scrubd'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    split = json.loads((OUT / 'split_summary.json').read_text(encoding='utf-8'))
    roles_hash = fingerprint(OUT / 'roles.csv')
    if roles_hash != protocol['roles_sha256'] or roles_hash != split['roles_sha256']:
        raise ValueError('Frozen roles changed')
    revision = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != protocol['source_revision']:
        raise ValueError('SCRUBD revision changed')
    cohort, texts, vectors = BASE.load_cohort('CD')
    roles = pd.read_csv(OUT / 'roles.csv', dtype={'id': str})
    if cohort.id.tolist() != roles.id.tolist() or len(cohort) != 739:
        raise ValueError('Cohort and roles are not aligned')
    y = cohort.label_reentrance.to_numpy(dtype=int)
    role = roles.role.to_numpy()
    train, cal, test = (np.flatnonzero(role == name) for name in ('train', 'calibration', 'test'))
    if [len(train), len(cal), len(test)] != [445, 147, 147]:
        raise ValueError('Unexpected frozen split')
    if roles.groupby('clone_component').role.nunique().max() != 1:
        raise ValueError('Clone role leakage')
    candidates = []
    for name in ('structural', 'character_tfidf'):
        data = vectors if name == 'structural' else np.asarray(texts)
        model = BASE.model_for(name)
        model.fit(data[train], y[train])
        probability = model.predict_proba(data[cal])[:, 1]
        choices = []
        for threshold in np.round(np.arange(.10, .901, .05), 2):
            pred = probability >= threshold
            choices.append((balanced_accuracy_score(y[cal], pred),
                            f1_score(y[cal], pred, zero_division=0),
                            -abs(threshold - .5), float(threshold)))
        ba, f1, _, threshold = max(choices)
        candidates.append({'name': name, 'threshold': threshold,
                           'calibration_balanced_accuracy': float(ba),
                           'calibration_f1': float(f1)})
    winner = max(candidates, key=lambda item:
                 (item['calibration_balanced_accuracy'], item['calibration_f1'],
                  -abs(item['threshold'] - .5)))
    print('Calibration-only selection:', json.dumps({'candidates': candidates, 'selected': winner}))
    data = vectors if winner['name'] == 'structural' else np.asarray(texts)
    model = BASE.model_for(winner['name'])
    fit_rows = np.r_[train, cal]
    model.fit(data[fit_rows], y[fit_rows])
    probabilities = model.predict_proba(data[test])[:, 1]
    predicted = probabilities >= winner['threshold']
    lexical = vectors[test, 8] > 0
    result_rows = roles.iloc[test][['id', 'source_file', 'label_reentrance', 'clone_component']].copy()
    result_rows['probability'] = probabilities
    result_rows['selected_model'] = predicted.astype(int)
    result_rows['lexical_mapping_rule'] = lexical.astype(int)
    result_rows.to_csv(OUT / 'test_predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {name: BASE.metrics(y[test], decision) for name, decision in
               (('selected_model', predicted), ('lexical_mapping_rule', lexical),
                ('all_positive', np.ones(len(test), dtype=int)))}
    rng = np.random.default_rng(42)
    files = result_rows.source_file.to_numpy()
    clusters = [np.flatnonzero(files == name) for name in sorted(set(files))]
    values = []
    for _ in range(1000):
        sample = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
        if len(np.unique(y[test][sample])) == 2:
            values.append(balanced_accuracy_score(y[test][sample], predicted[sample]))
    results['selected_model']['file_bootstrap_balanced_accuracy_95'] = np.quantile(values, [.025, .975]).tolist()
    selected = results['selected_model']
    numeric_gate = (selected['precision'] >= .60 and selected['recall'] >= .60 and
                    selected['balanced_accuracy'] > .60 and
                    selected['file_bootstrap_balanced_accuracy_95'][0] > .50)
    joblib.dump({'model': model, 'name': winner['name'], 'threshold': winner['threshold']},
                OUT / 'model.joblib')
    report = {'source_revision': revision, 'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'roles_sha256': fingerprint(OUT / 'roles.csv'),
              'predictions_sha256': fingerprint(OUT / 'test_predictions.csv'),
              'train_n': len(train), 'calibration_n': len(cal), 'test_n': len(test),
              'candidates': candidates, 'selected': winner, 'results': results,
              'numeric_gate_passed': numeric_gate, 'external_confirmation': False,
              'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
