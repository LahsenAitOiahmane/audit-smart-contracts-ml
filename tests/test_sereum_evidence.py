"""Keep the pinned attack-source screen separate from held-out results."""
import json
from pathlib import Path

import pandas as pd

from scripts_b.protocols import fingerprint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/sereum_attacks_v1'


def test_attack_candidates_and_baseline_scores_have_frozen_provenance():
    inventory = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    screen = json.loads((OUT / 'screen.json').read_text(encoding='utf-8'))
    model_report = json.loads((ROOT / 'experiments/mixed_source_v1/results.json').read_text(encoding='utf-8'))
    candidates = pd.read_csv(OUT / 'attacked_source_inventory.csv', dtype=str)
    scored = pd.read_csv(OUT / 'novel_attack_screen.csv', dtype=str)
    assert inventory['inventory_sha256'] == screen['source_inventory_sha256'] == fingerprint(
        OUT / 'attacked_source_inventory.csv')
    assert screen['screen_sha256'] == fingerprint(OUT / 'novel_attack_screen.csv')
    assert screen['baseline_model_sha256'] == model_report['model_sha256']
    assert inventory['verified_attack_labels'] == len(candidates) == 18
    assert inventory['reason_counts'] == candidates.reason.value_counts().to_dict()
    assert set(scored.address) == set(candidates.loc[candidates.reason == 'novel_candidate', 'address'])
    assert len(scored) == 4 and scored.baseline_decision.astype(int).sum() == 3
    assert scored.cohort_role.eq('development_candidate').all()
