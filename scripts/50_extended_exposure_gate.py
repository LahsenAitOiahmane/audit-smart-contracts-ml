"""Replay unchanged model predictions with an expanded exposure heuristic."""
import importlib
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.external_exposure import exposure_rows
from scripts_b.protocols import fingerprint, save_json

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/call_graph_gate_v3'
OLD = ROOT / 'experiments/call_graph_v1'


@lru_cache(maxsize=512)
def exposure(path):
    return exposure_rows(path.read_bytes())


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    old_result = json.loads((OLD / 'results.json').read_text(encoding='utf-8'))
    if old_result['predictions_sha256'] != fingerprint(OLD / 'predictions.csv'):
        raise ValueError('Old predictions changed')
    old = pd.read_csv(OLD / 'predictions.csv', dtype={'id': str})
    cohort = pd.read_csv(ROOT / 'experiments/scrubd_functions_v1/cd_cohort.csv', dtype={'id': str})
    lookup = cohort.set_index('id')
    gated = []
    for dataset, subset in old.groupby('dataset'):
        for row in subset.itertuples(index=False):
            if dataset == 'scrubd_test':
                item = lookup.loc[row.id]
                path = ROOT / '.tools/scrubd/SCRUBD-CD/data/solidity_codes' / item.source_file
                matches = [flag for fn, flag in exposure(path)
                           if (fn.contract, fn.name, fn.start_line) ==
                           (item.contract, item['function'], int(item.start_line))]
                if len(matches) != 1:
                    raise ValueError(f'Ambiguous function: {row.id}')
                exposed = matches[0]
            else:
                path = ((ROOT / '.tools/fuerst' / row.id) if dataset == 'fuerst' else
                        ROOT / '.tools/foscari/benchmarks/RSD/src' /
                        (row.id.removeprefix('rsd/') + '.sol'))
                exposed = any(flag for _, flag in exposure(path))
            gated.append({'dataset': dataset, 'id': row.id,
                          'label_reentrance': int(row.label_reentrance),
                          'original_decision': int(row.decision), 'exposed': int(exposed),
                          'decision': int(bool(row.decision) and exposed)})
    frame = pd.DataFrame(gated).sort_values(['dataset', 'id'])
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n')
    results = {}
    for dataset, subset in frame.groupby('dataset'):
        metrics = BASE.metrics(subset.label_reentrance.to_numpy(dtype=int),
                               subset.decision.to_numpy(dtype=int))
        removed = subset[(subset.original_decision == 1) & (subset.decision == 0)]
        metrics['false_alerts_removed'] = int((removed.label_reentrance == 0).sum())
        metrics['true_positives_lost'] = int((removed.label_reentrance == 1).sum())
        results[dataset] = metrics
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'original_predictions_sha256': fingerprint(OLD / 'predictions.csv'),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'results': results, 'interpretation': protocol['interpretation']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
