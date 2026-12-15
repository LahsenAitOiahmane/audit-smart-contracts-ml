"""Check the frozen structural candidate on existing cross-corpus cohorts."""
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

from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import features

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/structure_diagnostic_v1'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    roles_file = ROOT / 'experiments/scrubd_real_v2/roles.csv'
    if fingerprint(roles_file) != protocol['roles_sha256']:
        raise ValueError('SCRUBD roles changed')
    cohort, _, vectors = BASE.load_cohort('CD')
    roles = pd.read_csv(roles_file, dtype={'id': str})
    if cohort.id.tolist() != roles.id.tolist():
        raise ValueError('SCRUBD cohort changed')
    y = cohort.label_reentrance.to_numpy(dtype=int)
    fit = np.flatnonzero(roles.role.to_numpy() != 'test')
    test = np.flatnonzero(roles.role.to_numpy() == 'test')
    model = BASE.model_for('structural')
    model.fit(vectors[fit], y[fit])
    threshold = protocol['threshold']
    rows = []
    probabilities = model.predict_proba(vectors[test])[:, 1]
    for index, p in zip(test, probabilities):
        rows.append({'dataset': 'scrubd_test', 'id': cohort.iloc[index].id,
                     'label_reentrance': int(y[index]), 'score': float(p),
                     'decision': int(p >= threshold)})
    external = pd.read_csv(ROOT / 'experiments/source_transfer_v1/cohort.csv', dtype={'id': str})
    for row in external.itertuples(index=False):
        path = ((ROOT / '.tools/fuerst' / row.id) if row.dataset == 'fuerst' else
                ROOT / '.tools/foscari/benchmarks/RSD/src' / (row.id.removeprefix('rsd/') + '.sol'))
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != row.source_sha256:
            raise ValueError(f'Source changed: {row.id}')
        functions = extract_functions(source)
        x = np.stack([features(fn.state_declarations + '\n' + fn.code) for fn in functions])
        p = float(np.max(model.predict_proba(x)[:, 1]))
        rows.append({'dataset': row.dataset, 'id': row.id,
                     'label_reentrance': int(row.label_reentrance), 'score': p,
                     'decision': int(p >= threshold)})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {name: BASE.metrics(part.label_reentrance.to_numpy(dtype=int),
                                  part.decision.to_numpy(dtype=int))
               for name, part in frame.groupby('dataset')}
    joblib.dump({'model': model, 'name': 'structural', 'threshold': threshold}, OUT / 'model.joblib')
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'results': results, 'interpretation': protocol['interpretation']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
