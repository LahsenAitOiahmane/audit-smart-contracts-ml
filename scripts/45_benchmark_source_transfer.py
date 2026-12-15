"""Apply the frozen SCRUBD model to Fürst and Foscari source benchmarks."""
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
from sklearn.metrics import f1_score

from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import features

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/source_transfer_v1'
MODEL = ROOT / 'experiments/scrubd_real_v2/model.joblib'
FUERST = ROOT / '.tools/fuerst'
RSD = ROOT / '.tools/foscari/benchmarks/RSD/src'


def source_path(row):
    return FUERST / row.id if row.dataset == 'fuerst' else RSD / (row.id.removeprefix('rsd/') + '.sol')


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    model_hash = fingerprint(MODEL)
    if model_hash != protocol['model_sha256'] or model_hash != inventory['source_model_sha256']:
        raise ValueError('Model artifact changed')
    if fingerprint(OUT / 'cohort.csv') != protocol['cohort_sha256']:
        raise ValueError('Frozen source cohort changed')
    revisions = {'fuerst': subprocess.check_output(['git', '-C', str(FUERST), 'rev-parse', 'HEAD'], text=True).strip(),
                 'foscari': subprocess.check_output(['git', '-C', str(ROOT / '.tools/foscari'), 'rev-parse', 'HEAD'], text=True).strip()}
    if revisions['fuerst'] != protocol['fuerst_revision'] or revisions['foscari'] != protocol['foscari_revision']:
        raise ValueError('External source revision changed')
    artifact = joblib.load(MODEL)
    if artifact['threshold'] != protocol['model_threshold']:
        raise ValueError('Frozen threshold changed')
    cohort = pd.read_csv(OUT / 'cohort.csv', dtype={'id': str, 'group': str})
    fuerst_rule = pd.read_csv(ROOT / 'experiments/fuerst_external_v1/predictions.csv', dtype={'id': str})
    rsd_rule = pd.read_csv(ROOT / 'experiments/source_rule_v1/predictions.csv', dtype={'id': str})
    rules = {('fuerst', row.id): bool(row.call_then_mapping_write) for _, row in fuerst_rule.iterrows()}
    rules.update({('rsd', row.id): bool(row.call_then_mapping_write)
                  for _, row in rsd_rule.loc[rsd_rule.cohort == 'RSD'].iterrows()})
    rows = []
    for row in cohort.itertuples(index=False):
        source = source_path(row).read_bytes()
        if hashlib.sha256(source).hexdigest() != row.source_sha256:
            raise ValueError(f'Source changed: {row.id}')
        functions = extract_functions(source)
        if len(functions) != row.named_functions:
            raise ValueError(f'Function count changed: {row.id}')
        texts = [fn.state_declarations + '\n' + fn.code for fn in functions]
        data = np.stack([features(text) for text in texts]) if artifact['name'] == 'structural' else texts
        probabilities = artifact['model'].predict_proba(data)[:, 1]
        score = float(np.max(probabilities))
        rows.append({'dataset': row.dataset, 'id': row.id, 'group': row.group,
                     'label_reentrance': int(row.label_reentrance),
                     'named_functions': len(functions), 'max_function_score': score,
                     'selected_model': int(score >= artifact['threshold']),
                     'lexical_mapping_rule': int(rules[(row.dataset, row.id)])})
    predictions = pd.DataFrame(rows)
    predictions.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {}
    rng = np.random.default_rng(42)
    for dataset, subset in predictions.groupby('dataset'):
        y = subset.label_reentrance.to_numpy(dtype=int)
        selected = subset.selected_model.to_numpy(dtype=int)
        baseline = subset.lexical_mapping_rule.to_numpy(dtype=int)
        result = {name: BASE.metrics(y, decision) for name, decision in
                  (('selected_model', selected), ('lexical_mapping_rule', baseline),
                   ('all_positive', np.ones(len(y), dtype=int)))}
        groups = subset.group.to_numpy()
        clusters = [np.flatnonzero(groups == key) for key in sorted(set(groups))]
        scores = []
        for _ in range(1000):
            sample = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
            scores.append(f1_score(y[sample], selected[sample], zero_division=0))
        result['selected_model']['group_bootstrap_f1_95'] = np.quantile(scores, [.025, .975]).tolist()
        results[dataset] = result
    fuerst = predictions.loc[predictions.dataset == 'fuerst'].copy()
    fuerst['category'] = fuerst.id.str.split('/').str[0]
    categories = {name: BASE.metrics(part.label_reentrance.to_numpy(dtype=int),
                                      part.selected_model.to_numpy(dtype=int))
                  for name, part in fuerst.groupby('category')}
    report = {'source_model_sha256': fingerprint(MODEL),
              'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'inventory_sha256': fingerprint(OUT / 'inventory.json'),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'revisions': revisions, 'threshold': artifact['threshold'],
              'aggregation': 'maximum named-function probability',
              'results': results, 'fuerst_categories': categories,
              'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
