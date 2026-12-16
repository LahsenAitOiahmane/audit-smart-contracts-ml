"""Check that interaction-kind and write-order features preserve key distinctions."""
from scripts_b.interaction_features import feature_rows


def test_send_and_value_call_have_distinct_write_order_features():
    source = b'''
    pragma solidity ^0.8.0;
    contract Sample {
        mapping(address => uint) balances;
        function refund() public {
            balances[msg.sender] = 1;
            payable(msg.sender).send(1);
            balances[msg.sender] = 0;
        }
        function withdraw() public {
            (bool ok,) = msg.sender.call{value: 1}("");
            balances[msg.sender] = 0;
        }
    }
    '''
    rows = {fn.name: vector for fn, vector in feature_rows(source)}
    refund, withdraw = rows['refund'][19:], rows['withdraw'][19:]
    assert len(refund) == len(withdraw) == 11
    assert refund[3] == 1 and refund[6] == 1 and refund[9] == 1
    assert refund[0] == refund[7] == refund[8] == 0
    assert withdraw[0] == withdraw[5] == withdraw[7] == withdraw[8] == 1
    assert withdraw[3] == withdraw[9] == 0


def test_interaction_model_evidence_replays_committed_confusion():
    import json
    from pathlib import Path

    import joblib
    import pandas as pd

    from scripts_b.protocols import fingerprint

    out = Path(__file__).resolve().parents[1] / 'experiments/interaction_model_v1'
    report = json.loads((out / 'results.json').read_text(encoding='utf-8'))
    predictions = pd.read_csv(out / 'predictions.csv', dtype={'id': str})
    assert fingerprint(out / 'predictions.csv') == report['predictions_sha256']
    assert fingerprint(out / 'model.joblib') == report['model_sha256']
    artifact = joblib.load(out / 'model.joblib')
    assert artifact['threshold'] == report['threshold']
    assert len(artifact['extra_features']) == 19
    assert not predictions.duplicated(['dataset', 'id']).any()
    for dataset, group in predictions.groupby('dataset'):
        for name, decision in [('candidate', group.decision),
                               ('baseline', group.baseline_decision)]:
            metrics = report['results'][dataset][name]
            assert metrics['n'] == len(group)
            assert metrics['true_positive'] == int(((group.label_reentrance == 1) & (decision == 1)).sum())
            assert metrics['false_positive'] == int(((group.label_reentrance == 0) & (decision == 1)).sum())
