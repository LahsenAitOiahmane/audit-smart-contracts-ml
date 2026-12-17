"""Ensure the InPlus development diagnostic retains its source and model trail."""
import json
from pathlib import Path

import pandas as pd

from scripts_b.protocols import fingerprint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/inplus_reentrancy_v1'


def test_novel_positive_families_and_scores_are_frozen():
    source_inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    novelty = json.loads((OUT / 'positive_novelty_inventory.json').read_text(encoding='utf-8'))
    screen = json.loads((OUT / 'novel_positive_screen.json').read_text(encoding='utf-8'))
    audit = pd.read_csv(OUT / 'positive_novelty_audit.csv', dtype=str)
    scores = pd.read_csv(OUT / 'novel_positive_screen.csv', dtype=str)
    model_report = json.loads((ROOT / 'experiments/mixed_source_v1/results.json').read_text(encoding='utf-8'))
    assert source_inventory['manifest_sha256'] == novelty['manifest_sha256'] == fingerprint(OUT / 'manifest.csv')
    assert novelty['audit_sha256'] == screen['novelty_audit_sha256'] == fingerprint(OUT / 'positive_novelty_audit.csv')
    assert screen['screen_sha256'] == fingerprint(OUT / 'novel_positive_screen.csv')
    assert screen['baseline_model_sha256'] == model_report['model_sha256']
    assert len(audit) == 12 and audit.family_representative.nunique() == 5
    assert set(scores.address) == set(audit.loc[
        (audit.address == audit.family_representative) & (audit.eligible_new_family == 'True'), 'address'])
    assert len(scores) == 2 and scores.baseline_decision.astype(int).sum() == 1
