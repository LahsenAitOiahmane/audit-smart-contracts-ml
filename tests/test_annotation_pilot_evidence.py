"""Check the review queue is reproducible and contains no prefilled verdict."""
import importlib
import json
from pathlib import Path

import pandas as pd

from scripts_b.protocols import fingerprint

OUT = Path(__file__).resolve().parents[1] / 'experiments/annotation_pilot_v1'


def test_review_queue_and_independent_forms_are_consistent():
    selection = json.loads((OUT / 'selection.json').read_text(encoding='utf-8'))
    inventory = json.loads((OUT / 'queue_inventory.json').read_text(encoding='utf-8'))
    forms = json.loads((OUT / 'review_forms.json').read_text(encoding='utf-8'))
    assert selection['candidate_manifest_sha256'] == fingerprint(OUT / 'candidate_manifest.csv')
    assert inventory['review_queue_sha256'] == forms['queue_sha256'] == fingerprint(OUT / 'review_queue.csv')
    assert inventory['queue_audit_sha256'] == fingerprint(OUT / 'queue_audit.csv')
    queue = pd.read_csv(OUT / 'review_queue.csv', dtype={'source_id': str})
    audit = pd.read_csv(OUT / 'queue_audit.csv')
    assert len(queue) == 60 and queue.source_id.is_unique and queue.source_sha256.is_unique
    assert queue.selection_stratum.value_counts().to_dict() == {'interaction': 30, 'comparison': 30}
    assert (audit.reason == 'selected').sum() == len(queue)
    for name in ['reviewer_1_label', 'reviewer_2_label', 'final_label']:
        assert queue[name].isna().all()
    ids = []
    for reviewer in (1, 2):
        path = OUT / f'reviewer_{reviewer}_blank.csv'
        assert forms[f'reviewer_{reviewer}_sha256'] == fingerprint(path)
        frame = pd.read_csv(path, dtype={'source_id': str})
        assert set(frame.source_id) == set(queue.source_id)
        assert frame[['reviewer_code', 'contract_name', 'label', 'subtype',
                      'function_lines', 'reason']].isna().all().all()
        ids.append(frame.source_id.tolist())
    assert ids[0] != ids[1]


def test_review_forms_require_independent_complete_judgments(tmp_path):
    checker = importlib.import_module('scripts.77_check_review_forms')
    reference = pd.read_csv(OUT / 'review_queue.csv', dtype=str, keep_default_na=False)[checker.IDENTITY]
    paths = []
    for number in (1, 2):
        frame = pd.read_csv(OUT / f'reviewer_{number}_blank.csv', dtype=str, keep_default_na=False)
        frame['reviewer_code'] = f'R{number}'
        frame['contract_name'] = 'C'
        frame['label'] = 'negatif'
        frame['reason'] = 'Reviewed under pilot scope'
        frame.loc[frame.index[0], 'label'] = 'positif'
        frame.loc[frame.index[0], 'function_lines'] = 'C.f:10'
        path = tmp_path / f'filled_{number}.csv'
        frame.to_csv(path, index=False)
        paths.append(path)
    result = checker.compare(*paths, reference)
    assert len(result) == 60
    assert result.needs_adjudication.any()
    broken = pd.read_csv(paths[0], dtype=str, keep_default_na=False)
    broken.loc[broken.index[0], 'reason'] = ''
    broken.to_csv(paths[0], index=False)
    import pytest
    with pytest.raises(ValueError, match='reason required'):
        checker.compare(*paths, reference)
    broken.loc[broken.index[0], 'reason'] = 'Reviewed under pilot scope'
    broken.loc[broken.index[0], 'reviewer_code'] = 'R3'
    broken.to_csv(paths[0], index=False)
    with pytest.raises(ValueError, match='One reviewer code'):
        checker.compare(*paths, reference)


def test_solo_triage_is_tied_to_unlabeled_queue():
    inventory = json.loads((OUT / 'triage_inventory.json').read_text(encoding='utf-8'))
    queue = pd.read_csv(OUT / 'review_queue.csv', dtype=str, keep_default_na=False)
    sources = pd.read_csv(OUT / 'triage_sources.csv', dtype=str, keep_default_na=False)
    functions = pd.read_csv(OUT / 'triage_functions.csv', dtype=str, keep_default_na=False)
    assert inventory['queue_sha256'] == fingerprint(OUT / 'review_queue.csv')
    assert inventory['triage_sources_sha256'] == fingerprint(OUT / 'triage_sources.csv')
    assert inventory['triage_functions_sha256'] == fingerprint(OUT / 'triage_functions.csv')
    assert set(sources.source_id) == set(queue.source_id)
    assert sources.review_status.eq('unreviewed').all()
    assert len(functions) == inventory['functions'] == 1250
    assert int(sources.functions_with_assignment_after_call.astype(int).gt(0).sum()) == 4
    assert int(sources.functions_with_mapping_write_after_call.astype(int).sum()) == 0


def test_call_path_evidence_is_tied_to_same_queue():
    inventory = json.loads((OUT / 'call_path_inventory.json').read_text(encoding='utf-8'))
    paths = pd.read_csv(OUT / 'call_path_candidates.csv', dtype=str)
    queue = pd.read_csv(OUT / 'review_queue.csv', dtype=str)
    assert inventory['queue_sha256'] == fingerprint(OUT / 'review_queue.csv')
    assert inventory['candidates_sha256'] == fingerprint(OUT / 'call_path_candidates.csv')
    assert set(paths.source_id).issubset(set(queue.source_id))
    assert len(paths) == inventory['candidate_pairs'] == 17
    assert paths.source_id.nunique() == inventory['sources'] == 3
