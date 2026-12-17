"""Check that the feature experiment and transfer replay use fixed inputs."""
import json
from pathlib import Path

import pandas as pd

from scripts_b.protocols import fingerprint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/guarded_state_feature_v1'


def test_development_and_transfer_evidence_chain():
    inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    comparison = json.loads((OUT / 'comparison.json').read_text(encoding='utf-8'))
    transfer = json.loads((OUT / 'salzano_transfer.json').read_text(encoding='utf-8'))
    support = pd.read_csv(OUT / 'support_counts.csv')
    predictions = pd.read_csv(OUT / 'salzano_transfer_predictions.csv', dtype={'id': str})
    assert inventory['roles_sha256'] == fingerprint(ROOT / 'experiments/mixed_source_v1/roles.csv')
    assert inventory['quarantine_sha256'] == comparison['quarantine_sha256'] == fingerprint(
        ROOT / 'data/label_quarantine.csv')
    assert inventory['features_sha256'] == comparison['development_features_sha256'] == fingerprint(
        OUT / 'development_features.csv')
    assert inventory['support_sha256'] == fingerprint(OUT / 'support_counts.csv')
    assert comparison['calibration_predictions_sha256'] == fingerprint(OUT / 'calibration_predictions.csv')
    assert comparison['clean_base_sha256'] == fingerprint(OUT / 'clean_base.joblib')
    assert comparison['guarded_candidate_sha256'] == fingerprint(OUT / 'guarded_candidate.joblib')
    assert transfer['comparison_sha256'] == fingerprint(OUT / 'comparison.json')
    assert transfer['predictions_sha256'] == fingerprint(OUT / 'salzano_transfer_predictions.csv')
    assert support.n.sum() == comparison['train_n'] + comparison['calibration_n'] == 778
    assert support.feature_nonzero.sum() == inventory['feature_nonzero_clean'] == 49
    assert len(predictions) == 1126 and predictions.id.is_unique
    assert predictions.guarded_state_after_call.gt(0).sum() == transfer['sources_with_feature'] == 1
