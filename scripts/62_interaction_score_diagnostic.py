"""Summarize score ranking and source-level threshold saturation after fitting."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts_b.protocols import fingerprint, save_json

OUT = ROOT / 'experiments/interaction_model_v1'
CGT = ROOT / 'experiments/cgt_real_transfer_v1/clean_manifest.csv'


def main():
    result = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    predictions = OUT / 'predictions.csv'
    if fingerprint(predictions) != result['predictions_sha256']:
        raise ValueError('Predictions changed')
    frame = pd.read_csv(predictions, dtype={'id': str})
    cohorts = {}
    for name, group in frame.groupby('dataset'):
        cohorts[name] = {'n': len(group), 'roc_auc': float(roc_auc_score(group.label_reentrance, group.score)),
                         'score_min': float(group.score.min()),
                         'score_median': float(group.score.median()),
                         'score_max': float(group.score.max()),
                         'positive_decisions': int(group.decision.sum())}
    cgt = frame[frame.dataset == 'cgt_real'].merge(
        pd.read_csv(CGT, dtype={'fp_sol': str})[['fp_sol', 'named_functions']],
        left_on='id', right_on='fp_sol', validate='one_to_one')
    report = {'predictions_sha256': result['predictions_sha256'],
              'selected_threshold': result['threshold'], 'cohorts': cohorts,
              'cgt_score_named_function_correlation': float(cgt[['score', 'named_functions']].corr().iloc[0, 1]),
              'interpretation': 'CGT near-chance score ranking and 68/68 positive decisions indicate that the function-calibrated source maximum is not a useful discriminator there; correlation is descriptive, not causation.'}
    save_json(OUT / 'score_diagnostics.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
