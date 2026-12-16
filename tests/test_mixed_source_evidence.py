"""Check provenance separation and committed mixed-source evaluation evidence."""
import json
from pathlib import Path

import pandas as pd

from scripts_b.protocols import fingerprint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/mixed_source_v1'


def test_mixed_source_roles_and_predictions_are_consistent():
    inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    results = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    roles = pd.read_csv(OUT / 'roles.csv', dtype={'id': str})
    predictions = pd.read_csv(OUT / 'predictions.csv', dtype={'id': str})
    assert fingerprint(OUT / 'roles.csv') == inventory['roles_sha256'] == results['roles_sha256']
    assert fingerprint(OUT / 'predictions.csv') == results['predictions_sha256']
    assert fingerprint(OUT / 'model.joblib') == results['model_sha256']
    assert roles.id.is_unique and roles.source_sha256.is_unique
    assert set(roles.role) == {'train', 'calibration'}
    assert roles.groupby(['origin', 'role']).label_reentrance.nunique().eq(2).all()
    prior_hashes = set(pd.read_csv(ROOT / 'experiments/cgt_real_transfer_v1/clean_manifest.csv').source_sha256)
    prior_hashes.update(pd.read_csv(ROOT / 'experiments/source_transfer_v1/cohort.csv').source_sha256)
    assert not set(roles.source_sha256) & prior_hashes
    assert not predictions.duplicated(['dataset', 'id']).any()
    for dataset, group in predictions.groupby('dataset'):
        for name, column in [('candidate', 'decision'), ('gate_v2', 'gate_v2_decision')]:
            metrics = results['results'][dataset][name]
            decision = group[column]
            assert metrics['n'] == len(group)
            assert metrics['true_positive'] == int(((group.label_reentrance == 1) & (decision == 1)).sum())
            assert metrics['false_positive'] == int(((group.label_reentrance == 0) & (decision == 1)).sum())
