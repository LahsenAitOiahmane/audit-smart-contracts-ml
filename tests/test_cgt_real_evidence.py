"""Integrity checks for committed external source benchmark evidence."""
import json
from pathlib import Path

import pandas as pd

from scripts_b.protocols import fingerprint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/cgt_real_transfer_v1'


def test_cgt_real_predictions_follow_frozen_clean_cohort():
    clone = json.loads((OUT / 'clone_summary.json').read_text(encoding='utf-8'))
    results = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    clean = pd.read_csv(OUT / 'clean_manifest.csv', dtype={'fp_sol': str})
    audit = pd.read_csv(OUT / 'clone_audit.csv', dtype={'fp_sol': str})
    predictions = pd.read_csv(OUT / 'predictions.csv', dtype={'fp_sol': str})
    assert fingerprint(OUT / 'clean_manifest.csv') == clone['clean_manifest_sha256'] == results['clean_manifest_sha256']
    assert fingerprint(OUT / 'predictions.csv') == results['predictions_sha256']
    assert set(clean.fp_sol) == set(predictions.fp_sol) == set(audit.loc[audit.retained == 1, 'fp_sol'])
    assert clean.fp_sol.is_unique and predictions.fp_sol.is_unique
    retained = audit[audit.retained == 1]
    assert (retained[['near_training', 'mixed_label_component']].to_numpy() == 0).all()
    assert (retained.first_in_component == 1).all()
    matched = predictions.merge(clean[['fp_sol', 'label_reentrance']], on='fp_sol', validate='one_to_one')
    assert (matched.label_reentrance_x == matched.label_reentrance_y).all()
    assert (predictions.gate_v2_decision <= predictions.original_decision).all()
    assert (predictions.gate_v2_decision <= predictions.gate_v3_decision).all()
    for name in ('original', 'gate_v2', 'gate_v3'):
        report = results['results']['all'][name]
        decision = predictions[f'{name}_decision']
        for key, label, value in [('true_positive', 1, 1), ('false_positive', 0, 1),
                                  ('false_negative', 1, 0), ('true_negative', 0, 0)]:
            assert report[key] == int(((predictions.label_reentrance == label) &
                                       (decision == value)).sum())
