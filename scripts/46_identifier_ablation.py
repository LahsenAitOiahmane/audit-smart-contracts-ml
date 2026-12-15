"""Exploratory identifier-masking ablation with frozen SCRUBD roles and thresholds."""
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
from sklearn.metrics import balanced_accuracy_score, f1_score

from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions
from scripts_b.solidity_normalize import normalize

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/identifier_ablation_v3'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    roles_file = ROOT / 'experiments/scrubd_real_v2/roles.csv'
    if fingerprint(roles_file) != protocol['roles_sha256']:
        raise ValueError('Roles changed')
    revision = subprocess.check_output(['git', '-C', str(ROOT / '.tools/scrubd'), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != protocol['source_revision']:
        raise ValueError('SCRUBD revision changed')
    cohort, texts, _ = BASE.load_cohort('CD')
    roles = pd.read_csv(roles_file, dtype={'id': str})
    if cohort.id.tolist() != roles.id.tolist():
        raise ValueError('Roles and cohort differ')
    data = np.asarray([normalize(text) for text in texts])
    y = cohort.label_reentrance.to_numpy(dtype=int)
    train, cal, test = (np.flatnonzero(roles.role.to_numpy() == role)
                        for role in ('train', 'calibration', 'test'))
    model = BASE.model_for('character_tfidf')
    model.fit(data[train], y[train])
    probability = model.predict_proba(data[cal])[:, 1]
    choices = []
    for threshold in np.round(np.arange(.10, .901, .05), 2):
        decision = probability >= threshold
        choices.append((balanced_accuracy_score(y[cal], decision),
                        f1_score(y[cal], decision, zero_division=0),
                        -abs(threshold - .5), float(threshold)))
    cal_ba, cal_f1, _, threshold = max(choices)
    model.fit(data[np.r_[train, cal]], y[np.r_[train, cal]])
    predictions = []
    for index in test:
        p = float(model.predict_proba(data[index:index+1])[:, 1][0])
        predictions.append({'dataset': 'scrubd_test', 'id': cohort.iloc[index].id,
                            'label_reentrance': int(y[index]), 'score': p,
                            'decision': int(p >= threshold)})
    external = pd.read_csv(ROOT / 'experiments/source_transfer_v1/cohort.csv', dtype={'id': str})
    for row in external.itertuples(index=False):
        path = ((ROOT / '.tools/fuerst' / row.id) if row.dataset == 'fuerst' else
                ROOT / '.tools/foscari/benchmarks/RSD/src' / (row.id.removeprefix('rsd/') + '.sol'))
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != row.source_sha256:
            raise ValueError(f'Source changed: {row.id}')
        functions = extract_functions(source)
        function_texts = [normalize(fn.state_declarations + '\n' + fn.code) for fn in functions]
        p = float(np.max(model.predict_proba(function_texts)[:, 1]))
        predictions.append({'dataset': row.dataset, 'id': row.id,
                            'label_reentrance': int(row.label_reentrance), 'score': p,
                            'decision': int(p >= threshold)})
    frame = pd.DataFrame(predictions)
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {name: BASE.metrics(part.label_reentrance.to_numpy(dtype=int),
                                  part.decision.to_numpy(dtype=int))
               for name, part in frame.groupby('dataset')}
    joblib.dump({'model': model, 'name': 'normalized_character_tfidf', 'threshold': threshold},
                OUT / 'model.joblib')
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'roles_sha256': fingerprint(roles_file),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'threshold': threshold, 'calibration_balanced_accuracy': float(cal_ba),
              'calibration_f1': float(cal_f1), 'results': results,
              'interpretation': protocol['interpretation']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
