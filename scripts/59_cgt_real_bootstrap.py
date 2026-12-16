"""Paired class-stratified uncertainty for the CGT real-source diagnostic."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts_b.protocols import fingerprint, save_json

OUT = ROOT / 'experiments/cgt_real_transfer_v1'
EXPECTED = 'dd5aa1bacac772b92184fc44549abcfc4bb7dff3271daf33aa80fa55a32ef299'


def ba(y, decision):
    return .5 * (np.mean(decision[y == 1] == 1) + np.mean(decision[y == 0] == 0))


def main():
    path = OUT / 'predictions.csv'
    if fingerprint(path) != EXPECTED:
        raise ValueError('Frozen predictions changed')
    frame = pd.read_csv(path)
    y = frame.label_reentrance.to_numpy(dtype=int)
    decisions = {name: frame[f'{name}_decision'].to_numpy(dtype=int)
                 for name in ('original', 'gate_v2', 'gate_v3')}
    classes = [np.flatnonzero(y == label) for label in (0, 1)]
    rng = np.random.default_rng(43)
    draws = {name: [] for name in decisions}
    for _ in range(10000):
        sample = np.concatenate([rng.choice(index, size=len(index), replace=True)
                                 for index in classes])
        for name, decision in decisions.items():
            draws[name].append(ba(y[sample], decision[sample]))
    report = {'input_predictions_sha256': EXPECTED,
              'method': '10,000 paired class-stratified bootstrap resamples, seed 43; treats retained sources as independent',
              'n_positive': len(classes[1]), 'n_safe': len(classes[0]),
              'balanced_accuracy': {name: {'estimate': ba(y, decision),
                                          'bootstrap_95': np.quantile(draws[name], [.025, .975]).tolist()}
                                    for name, decision in decisions.items()},
              'paired_gain_over_original': {name: {'estimate': ba(y, decisions[name]) - ba(y, decisions['original']),
                                                  'bootstrap_95': np.quantile(np.asarray(draws[name]) - np.asarray(draws['original']), [.025, .975]).tolist()}
                                            for name in ('gate_v2', 'gate_v3')},
              'limitation': 'The sample was assembled after prior project work; clone filtering and bootstrap do not prove label correctness or source independence.'}
    save_json(OUT / 'uncertainty.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
