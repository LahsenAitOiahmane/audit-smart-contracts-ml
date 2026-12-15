"""Paired class-stratified uncertainty for the clone-filtered CGT diagnostic."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts_b.protocols import fingerprint, save_json

OUT = ROOT / 'experiments/call_graph_gate_cgt_clone_v1'
EXPECTED = '98871273f7c1dad8667d0fea6c8a7a2951e3eecc49ec83170c2a990a665a5c87'


def balanced_accuracy(y, decision):
    return .5 * (np.mean(decision[y == 1] == 1) + np.mean(decision[y == 0] == 0))


def main():
    path = OUT / 'predictions.csv'
    if fingerprint(path) != EXPECTED:
        raise ValueError('Clone-filtered predictions changed')
    frame = pd.read_csv(path)
    y = frame.label_reentrance.to_numpy(dtype=int)
    decisions = {name: frame[f'{name}_decision'].to_numpy(dtype=int)
                 for name in ('original', 'gate_v2', 'gate_v3')}
    classes = {value: np.flatnonzero(y == value) for value in (0, 1)}
    rng = np.random.default_rng(42)
    draws = {name: [] for name in decisions}
    for _ in range(10000):
        sample = np.concatenate([rng.choice(index, size=len(index), replace=True)
                                 for index in classes.values()])
        for name, decision in decisions.items():
            draws[name].append(balanced_accuracy(y[sample], decision[sample]))
    report = {'input_predictions_sha256': EXPECTED, 'method': '10,000 paired bootstrap resamples within each label, seed 42; treats retained sources as independent',
              'n_positive': len(classes[1]), 'n_safe': len(classes[0]),
              'balanced_accuracy': {name: {'estimate': balanced_accuracy(y, decision),
                                          'bootstrap_95': np.quantile(draws[name], [.025, .975]).tolist()}
                                    for name, decision in decisions.items()},
              'paired_difference': {name: {'estimate': balanced_accuracy(y, decisions[name]) - balanced_accuracy(y, decisions['original']),
                                           'bootstrap_95': np.quantile(np.asarray(draws[name]) - np.asarray(draws['original']), [.025, .975]).tolist()}
                                    for name in ('gate_v2', 'gate_v3')},
              'limitation': 'Post-hoc interval; near-duplicate filtering does not prove independence or correct source-level labels.'}
    save_json(OUT / 'uncertainty.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
