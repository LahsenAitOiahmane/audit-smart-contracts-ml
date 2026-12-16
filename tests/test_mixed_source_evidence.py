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


def test_error_analysis_and_interaction_candidate_match_frozen_predictions():
    base = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    analysis = json.loads((OUT / 'error_analysis.json').read_text(encoding='utf-8'))
    assert analysis['predictions_sha256'] == base['predictions_sha256']
    assert analysis['detail_sha256'] == fingerprint(OUT / 'error_analysis.csv')
    detail = pd.read_csv(OUT / 'error_analysis.csv', dtype={'id': str})
    for dataset, group in detail.groupby('dataset'):
        missed = group[(group.label_reentrance == 1) & (group.decision == 0)]
        assert analysis['summary'][dataset]['missed'] == len(missed)

    candidate = ROOT / 'experiments/source_interaction_v1'
    result = json.loads((candidate / 'results.json').read_text(encoding='utf-8'))
    assert result['roles_sha256'] == base['roles_sha256']
    assert result['prior_predictions_sha256'] == base['predictions_sha256']
    assert result['protocol_sha256'] == fingerprint(candidate / 'protocol.json')
    assert result['model_sha256'] == fingerprint(candidate / 'model.joblib')
    assert result['predictions_sha256'] == fingerprint(candidate / 'predictions.csv')
    predictions = pd.read_csv(candidate / 'predictions.csv', dtype={'id': str})
    assert not predictions.duplicated(['dataset', 'id']).any()
    for dataset, group in predictions.groupby('dataset'):
        metrics = result['results'][dataset]['candidate']
        assert metrics['n'] == len(group)
        for key, label, decision in [('true_positive', 1, 1), ('false_positive', 0, 1),
                                     ('false_negative', 1, 0), ('true_negative', 0, 0)]:
            assert metrics[key] == int(((group.label_reentrance == label) &
                                        (group.interaction_decision == decision)).sum())
