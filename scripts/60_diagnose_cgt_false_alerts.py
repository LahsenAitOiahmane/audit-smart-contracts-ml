"""Describe CGT false alerts and an aligned-function gate without fitting."""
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

from scripts_b.call_graph_features import feature_rows
from scripts_b.protocols import fingerprint, save_json

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/cgt_error_analysis_v1'
SOURCE = ROOT / '.tools/cgt_upstream'
PREDICTIONS = ROOT / 'experiments/cgt_real_transfer_v1/predictions.csv'
MANIFEST = ROOT / 'experiments/cgt_real_transfer_v1/clean_manifest.csv'
MODEL = ROOT / 'experiments/call_graph_v1/model.joblib'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    if fingerprint(PREDICTIONS) != protocol['input_predictions_sha256'] or fingerprint(MODEL) != protocol['model_sha256']:
        raise ValueError('Frozen inputs changed')
    if subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip() != 'f8cd72cf7fbbfebc809c454667eee271706a4b2b':
        raise ValueError('CGT revision changed')
    predictions = pd.read_csv(PREDICTIONS, dtype={'fp_sol': str})
    manifest = pd.read_csv(MANIFEST, dtype={'fp_sol': str}).set_index('fp_sol')
    bundle = joblib.load(MODEL)
    if float(bundle['threshold']) != 0.45:
        raise ValueError('Frozen threshold changed')
    rows = []
    for row in predictions.itertuples(index=False):
        source = (SOURCE / 'source' / (row.fp_sol + '.sol')).read_bytes()
        if hashlib.sha256(source).hexdigest() != manifest.loc[row.fp_sol, 'source_sha256']:
            raise ValueError(f'Source changed: {row.fp_sol}')
        functions = feature_rows(source)
        vectors = np.stack([vector for _, vector in functions])
        scores = bundle['model'].predict_proba(vectors)[:, 1]
        top = int(np.argmax(scores))
        if abs(float(scores[top]) - row.score) > 1e-8:
            raise ValueError(f'Score replay differs: {row.fp_sol}')
        exposed = vectors[:, 16] > 0
        low_level_calls = int(vectors[:, 1].sum())
        send_transfer_calls = int(vectors[:, 4].sum())
        only_send_transfer = int(low_level_calls > 0 and low_level_calls == send_transfer_calls
                                 and vectors[:, 11].sum() == 0 and vectors[:, 12].sum() == 0)
        aligned = int(np.any((scores >= bundle['threshold']) & exposed))
        if int(np.any(exposed)) != row.gate_v2_exposed:
            raise ValueError(f'Exposure replay differs: {row.fp_sol}')
        fn, vector = functions[top]
        rows.append({'dataset': row.dataset, 'fp_sol': row.fp_sol,
                     'label_reentrance': int(row.label_reentrance),
                     'gate_v2_decision': int(row.gate_v2_decision),
                     'aligned_decision': aligned,
                     'named_functions': len(functions),
                     'exposed_functions': int(exposed.sum()),
                     'source_only_send_transfer': only_send_transfer,
                     'source_send_transfer_calls': send_transfer_calls,
                     'source_value_calls': int(vectors[:, 2].sum()),
                     'source_delegatecalls': int(vectors[:, 3].sum()),
                     'positive_scoring_functions': int(np.sum(scores >= bundle['threshold'])),
                     'top_contract': fn.contract, 'top_function': fn.name,
                     'top_score': float(scores[top]),
                     'top_exposed': int(exposed[top]),
                     'top_low_level_calls': int(vector[1]),
                     'top_contract_creations': int(vector[11]),
                     'top_typed_callbacks': int(vector[12]),
                     'top_mapping_writes_after_call': int(vector[8]),
                     'top_guard_marker': int(vector[18])})
    frame = pd.DataFrame(rows).sort_values(['dataset', 'fp_sol'])
    frame.to_csv(OUT / 'diagnostic.csv', index=False, lineterminator='\n', float_format='%.10f')
    summary = {}
    for group_name, group in [('all', frame), *frame.groupby('dataset')]:
        y = group.label_reentrance.to_numpy(dtype=int)
        summary[group_name] = {
            'gate_v2': BASE.metrics(y, group.gate_v2_decision.to_numpy(dtype=int)),
            'aligned': BASE.metrics(y, group.aligned_decision.to_numpy(dtype=int)),
            'false_alerts_top_unexposed': int(((group.label_reentrance == 0) &
                                              (group.gate_v2_decision == 1) &
                                              (group.top_exposed == 0)).sum()),
            'false_alerts_top_guard_marker': int(((group.label_reentrance == 0) &
                                                  (group.gate_v2_decision == 1) &
                                                  (group.top_guard_marker == 1)).sum()),
            'false_alerts_top_mapping_write_after_call': int(((group.label_reentrance == 0) &
                                                               (group.gate_v2_decision == 1) &
                                                               (group.top_mapping_writes_after_call > 0)).sum()),
            'false_alerts_only_send_transfer': int(((group.label_reentrance == 0) &
                                                    (group.gate_v2_decision == 1) &
                                                    (group.source_only_send_transfer == 1)).sum()),
            'true_positives_only_send_transfer': int(((group.label_reentrance == 1) &
                                                      (group.gate_v2_decision == 1) &
                                                      (group.source_only_send_transfer == 1)).sum())}
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'input_predictions_sha256': fingerprint(PREDICTIONS),
              'diagnostic_sha256': fingerprint(OUT / 'diagnostic.csv'),
              'summary': summary, 'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
