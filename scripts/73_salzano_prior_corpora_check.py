"""Exploratory transfer check on previously inspected corpora; no promotion claim."""
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts_b.clones import CloneIndex
from scripts_b.protocols import fingerprint, save_json

TRAIN = importlib.import_module('scripts.65_train_mixed_source')
PREPARE = importlib.import_module('scripts.69_prepare_salzano_transfer')
METRICS = importlib.import_module('scripts.39_train_scrubd_functions').metrics
OUT = ROOT / 'experiments/salzano_transfer_v1'


def main():
    training = json.loads((OUT / 'training.json').read_text(encoding='utf-8'))
    model_path = OUT / 'candidate.joblib'
    if fingerprint(model_path) != training['candidate_sha256']:
        raise ValueError('Candidate changed')
    candidate = joblib.load(model_path)
    manual = pd.read_csv(OUT / 'manual_development.csv', dtype={'id': str})
    manual_index = CloneIndex()
    for row in manual.itertuples(index=False):
        _, values = PREPARE.source_values(ROOT / row.source_path)
        manual_index.insert(row.id, values)
    prior_path = ROOT / 'experiments/mixed_source_v1/predictions.csv'
    prior_result = json.loads((ROOT / 'experiments/mixed_source_v1/results.json').read_text(encoding='utf-8'))
    if fingerprint(prior_path) != prior_result['predictions_sha256']:
        raise ValueError('Prior evaluation changed')
    cgt = pd.read_csv(ROOT / 'experiments/cgt_real_transfer_v1/clean_manifest.csv', dtype={'fp_sol': str})
    other = pd.read_csv(ROOT / 'experiments/source_transfer_v1/cohort.csv', dtype={'id': str})
    sources = {}
    for row in cgt.itertuples(index=False):
        sources[('cgt_real', row.fp_sol)] = (ROOT / '.tools/cgt_upstream/source' /
                                             (row.fp_sol + '.sol'), row.source_sha256)
    for row in other.itertuples(index=False):
        path = ((ROOT / '.tools/fuerst' / row.id) if row.dataset == 'fuerst' else
                ROOT / '.tools/foscari/benchmarks/RSD/src' / (row.id.removeprefix('rsd/') + '.sol'))
        sources[(row.dataset, row.id)] = (path, row.source_sha256)
    prior = pd.read_csv(prior_path, dtype={'id': str})
    scores, overlaps = [], []
    for row in prior.itertuples(index=False):
        path, expected = sources[(row.dataset, row.id)]
        vector = TRAIN.vector(path, expected)
        scores.append(float(candidate['model'].predict_proba(vector[None, :])[0, 1]))
        _, values = PREPARE.source_values(path)
        overlaps.append(bool(manual_index.matches(values)[0]))
    prior['manual_candidate_score'] = scores
    prior['manual_candidate_decision'] = (prior.manual_candidate_score >= candidate['threshold']).astype(int)
    prior['near_manual_development'] = overlaps
    prior.to_csv(OUT / 'prior_corpora_predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {}
    for dataset, all_rows in prior.groupby('dataset'):
        group = all_rows[~all_rows.near_manual_development]
        labels = group.label_reentrance.to_numpy(dtype=int)
        results[dataset] = {
            'excluded_near_manual_development': int(all_rows.near_manual_development.sum()),
            'mixed_source_v1': METRICS(labels, group.decision.to_numpy(dtype=int)),
            'manual_candidate': METRICS(labels, group.manual_candidate_decision.to_numpy(dtype=int)),
            'manual_candidate_auc': float(roc_auc_score(labels, group.manual_candidate_score)),
        }
    report = {'candidate_sha256': fingerprint(model_path),
              'prior_predictions_sha256': fingerprint(prior_path),
              'predictions_sha256': fingerprint(OUT / 'prior_corpora_predictions.csv'),
              'results': results,
              'interpretation': 'Previously inspected corpora; exploratory stress check after independent hold-out scoring, not a fresh validation.'}
    save_json(OUT / 'prior_corpora_check.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
