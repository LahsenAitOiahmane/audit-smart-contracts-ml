"""Check committed whole-source transfer evidence without external source caches."""
import json
from pathlib import Path

import pandas as pd

from scripts_b.protocols import fingerprint

OUT = Path(__file__).resolve().parents[1] / 'experiments/source_model_transfer_v1'


def test_source_transfer_evidence_matches_predictions_and_clone_audit():
    report = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    predictions = pd.read_csv(OUT / 'predictions.csv', dtype={'id': str})
    audit = pd.read_csv(OUT / 'cgt_clone_audit.csv', dtype={'fp_sol': str})
    assert fingerprint(OUT / 'predictions.csv') == report['predictions_sha256']
    assert fingerprint(OUT / 'cgt_clone_audit.csv') == report['cgt_clone_audit_sha256']
    assert int(audit.near_development.sum()) == report['cgt_near_development_excluded']
    assert set(predictions.loc[predictions.dataset == 'cgt_real', 'id']) == set(
        audit.loc[audit.near_development == 0, 'fp_sol'])
    assert not predictions.duplicated(['dataset', 'id']).any()
    for dataset, group in predictions.groupby('dataset'):
        for name, column in [('source_model', 'decision'), ('gate_v2', 'gate_v2_decision')]:
            metrics = report['results'][dataset][name]
            decision = group[column]
            assert metrics['n'] == len(group)
            assert metrics['true_positive'] == int(((group.label_reentrance == 1) & (decision == 1)).sum())
            assert metrics['false_positive'] == int(((group.label_reentrance == 0) & (decision == 1)).sum())
