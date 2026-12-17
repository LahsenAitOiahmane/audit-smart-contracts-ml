"""Check frozen held-out separation and manual calibration artifacts."""
import json
from pathlib import Path

import pandas as pd

from scripts_b.protocols import fingerprint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/salzano_transfer_v1'


def test_sealed_transfer_artifacts_are_consistent():
    inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    training = json.loads((OUT / 'training.json').read_text(encoding='utf-8'))
    assert fingerprint(OUT / 'protocol.json') == inventory['protocol_sha256'] == training['protocol_sha256']
    assert fingerprint(OUT / 'held_out_manifest.csv') == inventory['held_out_manifest_sha256'] == training['held_out_manifest_sha256']
    assert fingerprint(OUT / 'manual_development.csv') == inventory['manual_development_sha256'] == training['manual_development_sha256']
    assert fingerprint(OUT / 'manual_oof.csv') == training['manual_oof_sha256']
    assert fingerprint(OUT / 'candidate.joblib') == training['candidate_sha256']
    held = pd.read_csv(OUT / 'held_out_manifest.csv', dtype={'id': str})
    manual = pd.read_csv(OUT / 'manual_development.csv', dtype={'id': str})
    oof = pd.read_csv(OUT / 'manual_oof.csv', dtype={'id': str})
    assert held.id.is_unique and manual.id.is_unique
    assert 'label_reentrance' not in held.columns and 'tag' not in held.columns
    assert not set(held.loc[held.role == 'held_out', 'source_sha256']) & set(manual.source_sha256)
    assert set(oof.id) == set(manual.id)
    assert oof.fold.between(0, 4).all() and oof.oof_score.between(0, 1).all()
    assert training['manual_n'] == len(manual)
    assert training['manual_positives'] == int(manual.label_reentrance.sum())


def test_held_out_metrics_match_frozen_predictions():
    results = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    diagnostic = json.loads((OUT / 'threshold_diagnostic.json').read_text(encoding='utf-8'))
    prior_check = json.loads((OUT / 'prior_corpora_check.json').read_text(encoding='utf-8'))
    assert results['predictions_sha256'] == fingerprint(OUT / 'predictions.csv')
    assert results['training_sha256'] == fingerprint(OUT / 'training.json')
    assert diagnostic['predictions_sha256'] == results['predictions_sha256']
    assert prior_check['predictions_sha256'] == fingerprint(OUT / 'prior_corpora_predictions.csv')
    predictions = pd.read_csv(OUT / 'predictions.csv', dtype={'id': str})
    manifest = pd.read_csv(OUT / 'held_out_manifest.csv', dtype={'id': str})
    assert predictions.id.is_unique
    assert set(predictions.id) == set(manifest.loc[manifest.role == 'held_out', 'id'])
    assert results['held_out_n'] == len(predictions)
    assert results['positives'] == int(predictions.label_reentrance.sum())
    for name in ('baseline', 'candidate'):
        decision = predictions[f'{name}_decision']
        metrics = results[name]
        for key, label, prediction in [('true_positive', 1, 1), ('false_positive', 0, 1),
                                       ('false_negative', 1, 0), ('true_negative', 0, 0)]:
            assert metrics[key] == int(((predictions.label_reentrance == label) &
                                        (decision == prediction)).sum())
    prior_predictions = pd.read_csv(OUT / 'prior_corpora_predictions.csv', dtype={'id': str})
    for dataset, group in prior_predictions.groupby('dataset'):
        assert prior_check['results'][dataset]['excluded_near_manual_development'] == int(group.near_manual_development.sum())
