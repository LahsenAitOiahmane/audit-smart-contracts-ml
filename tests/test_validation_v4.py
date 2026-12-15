from scripts_b.csv_io import read_contract_csv
import numpy as np
import pytest
import torch
from scripts_b.clones import CloneIndex, shingles, strip_metadata
from scripts_b.efficient_training import FullLengthBatchSampler, HomogeneousBiLSTM
from scripts_b.model import BiLSTMClassifier


def test_contract_csv_preserves_text_identifiers_and_numeric_measurements():
    from io import StringIO
    address = '0' * 39 + '1'
    frame = read_contract_csv(StringIO(
        f'id,address,group,label_reentrance,p_reentrance\n0001,{address},0002,1,0.75\n'
    ))
    assert frame.id.tolist() == ['0001']
    assert frame.address.tolist() == [address]
    assert frame.group.tolist() == ['0002']
    assert frame.label_reentrance.tolist() == [1]
    assert frame.p_reentrance.tolist() == [.75]


def test_metadata_removal_requires_complete_recognized_cbor():
    import cbor2
    code=b'\x60\x80\x52\x00'
    payload=cbor2.dumps({'solc':b'\x00\x08\x13'})
    assert strip_metadata(code+payload+len(payload).to_bytes(2,'big'))==(code,True)
    unknown=cbor2.dumps({'custom':123})
    raw=code+unknown+len(unknown).to_bytes(2,'big')
    assert strip_metadata(raw)==(raw,False)
    invalid=code+b'\xa1\xff\x00\x02'
    assert strip_metadata(invalid)==(invalid,False)


def test_clone_index_verifies_candidate_similarity_and_roundtrips(tmp_path):
    original=[f'OP{i}' for i in range(200)]
    values=shingles(original)
    index=CloneIndex();index.insert('a',values)
    near=original[:-1]+['OTHER']
    matches,_,_=index.matches(shingles(near))
    assert matches and matches[0][0]=='a' and matches[0][1]>=.9
    assert not index.matches(shingles([f'X{i}' for i in range(200)]))[0]
    path=tmp_path/'index.npz';index.save(path)
    assert CloneIndex.load(path).matches(values)[0]==[('a',1.)]


def test_length_sampler_preserves_all_observations_without_mixing_long_short():
    lengths=torch.tensor([4,4,4,2,1,4,3])
    sampler=FullLengthBatchSampler(lengths,3,42)
    batches=list(sampler)
    assert sorted(sum(batches,[]))==list(range(len(lengths)))
    assert len(batches)==len(sampler)
    assert all(bool((lengths[b]==4).all()) or bool((lengths[b]<4).all()) for b in batches)
    assert list(FullLengthBatchSampler(lengths,3,42))==batches


@pytest.mark.parametrize('lengths', [[5,5],[5,3]])
def test_fast_lstm_forward_and_gradients_match_packed_reference(lengths):
    torch.manual_seed(7)
    baseline=BiLSTMClassifier(10,emb_dim=4,hidden_size=3,num_layers=1,num_classes=1,dropout=0)
    optimized=HomogeneousBiLSTM(10,emb_dim=4,hidden_size=3,num_layers=1,num_classes=1,dropout=0)
    optimized.load_state_dict(baseline.state_dict())
    x=torch.tensor([[2,3,4,5,6,0],[4,5,6,7,8,0]])
    n=torch.tensor(lengths)
    x[torch.arange(6)[None,:]>=n[:,None]]=0
    expected=baseline(x,n);actual=optimized(x,n)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
    expected.sum().backward();actual.sum().backward()
    for a,b in zip(optimized.parameters(),baseline.parameters()):
        torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-5)


def test_mask_compaction_caps_before_dropping_masked_tokens():
    from scripts_b.keras_reference import compact_indices
    assert compact_indices([[1,2,0,3,0]],3)==[[3]]
    assert compact_indices([[0,0]],10)==[[0]]


def test_reference_metrics_include_every_batch_not_just_last(tmp_path):
    from scripts_b.keras_reference import train_compact
    class Utils:
        @staticmethod
        def pad_sequences(values,padding):
            return np.array(values)
    class Keras:
        utils=Utils
    class Model:
        def reset_metrics(self):pass
        def train_on_batch(self,x,target,return_dict):return {'accuracy':float(np.mean(target)),'loss':float(np.mean(1-target))}
        test_on_batch=train_on_batch
        def save(self,path):path.write_bytes(b'fixture')
    y=np.array([1]*32+[0]*2)
    ids=np.arange(len(y))
    history,evaluation=train_compact(Keras,Model(),[[1]]*len(y),y,dict(train=ids,val=ids,test=ids),1,42,tmp_path)
    assert evaluation['accuracy']==pytest.approx(32/34)
    assert evaluation['loss']==pytest.approx(2/34)
    assert history['accuracy'][0]==pytest.approx(32/34)


def test_committed_clone_roles_are_group_disjoint():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    frame=read_contract_csv(root/'experiments/validation_v4/groups.csv')
    assert not frame.id.duplicated().any()
    assert frame.groupby('group').role.nunique().max()==1
    assert set(frame.role)=={'train','base_selection','meta_fit','calibration','test'}
    for role in frame.role.unique():
        split=read_contract_csv(root/f'experiments/validation_v4/splits/{role}.csv')
        assert set(split.id)==set(frame.loc[frame.role==role,'id'])


def test_external_shift_candidate_is_evaluated_without_changing_cohort():
    import json
    from pathlib import Path
    from scripts_b.protocols import binary_metrics, fingerprint
    root=Path(__file__).resolve().parents[1]
    folder=root/'experiments/external_shift_v5'
    cohort=root/'experiments/validation_v4/external/cohort.csv'
    report=json.loads((folder/'diagnosis.json').read_text(encoding='utf-8'))
    assert report['external_cohort_sha256']==fingerprint(cohort)
    reference=read_contract_csv(cohort)
    predictions=read_contract_csv(folder/'predictions.csv')
    assert reference.id.tolist()==predictions.id.tolist()
    assert reference.label_reentrance.tolist()==predictions.label_reentrance.tolist()
    measured=binary_metrics(reference.label_reentrance,predictions.p_tfidf_logistic,report['threshold'])
    assert measured['f1']==pytest.approx(report['external']['f1'])
    assert measured['roc_auc']==pytest.approx(report['external']['roc_auc'])


def test_runtime_source_benchmark_has_separate_source_and_replayable_metrics():
    import json
    from pathlib import Path
    from scripts_b.protocols import binary_metrics, fingerprint
    root=Path(__file__).resolve().parents[1]/'experiments/runtime_source_v1'
    report=json.loads((root/'results.json').read_text(encoding='utf-8'))
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    assert report['protocol_sha256']==fingerprint(root/'protocol.json')
    assert report['cohort_sha256']==fingerprint(root/'cohort.csv')
    assert report['test_predictions_sha256']==fingerprint(root/'test_predictions.csv')
    cohort=read_contract_csv(root/'cohort.csv')
    predictions=read_contract_csv(root/'test_predictions.csv')
    assert not cohort.fp_runtime.duplicated().any()
    assert cohort.groupby('group').role.nunique().max()==1
    assert set(cohort.loc[cohort.role=='test','dataset'])=={protocol['held_out_source']}
    assert protocol['held_out_source'] not in set(cohort.loc[cohort.role!='test','dataset'])
    test=cohort.loc[cohort.role=='test'].sort_values('fp_runtime')
    assert predictions.fp_runtime.tolist()==test.fp_runtime.tolist()
    measured=binary_metrics(predictions.label_reentrance,predictions.p_reentrance,report['threshold_from_calibration'])
    assert measured['f1']==pytest.approx(report['held_out_test']['f1'])
    assert measured['roc_auc']==pytest.approx(report['held_out_test']['roc_auc'])


def test_runtime_inference_accepts_hex_and_rejects_invalid_input():
    from pathlib import Path
    from scripts_b.runtime_inference import predict_runtime_hex
    bundle=Path(__file__).resolve().parents[1]/'experiments/runtime_source_v1/model.joblib'
    result=predict_runtime_hex('0x6001600055',bundle)
    assert result['input']=='deployed_runtime_bytecode'
    assert result['n_opcodes']==3
    assert 0 <= result['score'] <= 1
    assert result['signal']==(result['score']>=result['threshold'])
    with pytest.raises(ValueError):
        predict_runtime_hex('0xxyz',bundle)


def test_foscari_benchmark_integrity_and_metrics():
    import json
    from pathlib import Path
    from scripts_b.protocols import fingerprint, binary_metrics
    root=Path(__file__).resolve().parents[1]
    folder=root/'experiments/foscari_rsd_v1'
    result=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    assert result['protocol_sha256']==fingerprint(folder/'protocol.json')
    assert result['predictions_sha256']==fingerprint(folder/'predictions.csv')
    assert result['exclusions_sha256']==fingerprint(folder/'exclusions.csv')
    assert result['model_sha256']==fingerprint(root/'experiments/validation_v4/external/xgboost.joblib')
    pred=read_contract_csv(folder/'predictions.csv')
    excluded=read_contract_csv(folder/'exclusions.csv')
    assert len(pred)+len(excluded)==result['total_scenarios']==154
    assert not pred.scenario.duplicated().any()
    assert set(pred.scenario).isdisjoint(set(excluded.scenario))
    m=binary_metrics(pred.label_reentrance,pred.p_reentrance,result['metrics']['threshold'])
    assert m['f1']==pytest.approx(result['metrics']['f1'])
    assert m['roc_auc']==pytest.approx(result['metrics']['roc_auc'])
    assert m['precision']==pytest.approx(result['metrics']['precision'])


def test_foscari_aggregated_inventory_counts_and_hash():
    import json
    from pathlib import Path
    from scripts_b.protocols import fingerprint
    folder=Path(__file__).resolve().parents[1]/'experiments/foscari_aggregated_inventory_v1'
    summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    frame=read_contract_csv(folder/'manifest.csv')
    assert summary['manifest_sha256']==fingerprint(folder/'manifest.csv')
    assert len(frame)==summary['checked_out_source_files']
    assert frame.label_reentrance.sum()==summary['source_labels']['reentrant']
    assert frame.has_compiled_artifact.sum()==summary['with_compiled_artifact']
    assert frame.single_artifact.sum()==summary['with_single_compiled_artifact']


def test_foscari_trained_model_keeps_scenarios_held_out():
    import json
    from pathlib import Path
    from scripts_b.protocols import binary_metrics, fingerprint
    root=Path(__file__).resolve().parents[1]/'experiments/foscari_train_v1'
    result=json.loads((root/'results.json').read_text(encoding='utf-8'))
    assert result['protocol_sha256']==fingerprint(root/'protocol.json')
    assert result['roles_sha256']==fingerprint(root/'roles.csv')
    assert result['test_predictions_sha256']==fingerprint(root/'test_predictions.csv')
    roles=read_contract_csv(root/'roles.csv')
    pred=read_contract_csv(root/'test_predictions.csv')
    assert roles.groupby('group').role.nunique().max()==1
    assert set(roles.loc[roles.role=='test','cohort'])=={'RSD'}
    assert set(roles.loc[roles.role!='test','cohort'])=={'aggregated'}
    assert set(pred.id)==set(roles.loc[roles.role=='test','id'])
    assert len(pred)==154
    metrics=binary_metrics(pred.label_reentrance,pred.p_reentrance,result['threshold_from_calibration'])
    assert metrics['f1']==pytest.approx(result['held_out_rsd']['f1'])
    assert metrics['roc_auc']==pytest.approx(result['held_out_rsd']['roc_auc'])


def test_source_screening_distinguishes_call_write_order():
    from scripts_b.source_structure import screen_source
    header='contract C { mapping(address=>uint) public balances; function withdraw() public {'
    call='msg.sender.call{value:balances[msg.sender]}("");'
    write='balances[msg.sender] = 0;'
    assert screen_source(header+call+write+'}')['signal']
    assert not screen_source(header+write+call+'}')['signal']
    with pytest.raises(ValueError):
        screen_source('  ')


def test_source_feature_experiment_and_rule_counts_replay():
    import json
    from pathlib import Path
    from scripts_b.protocols import binary_metrics, fingerprint
    root=Path(__file__).resolve().parents[1]/'experiments'
    folder=root/'foscari_source_v1'
    result=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    assert result['protocol_sha256']==fingerprint(folder/'protocol.json')
    assert result['roles_sha256']==fingerprint(folder/'roles.csv')
    assert result['test_predictions_sha256']==fingerprint(folder/'test_predictions.csv')
    roles=read_contract_csv(folder/'roles.csv')
    pred=read_contract_csv(folder/'test_predictions.csv')
    assert roles.groupby('group').role.nunique().max()==1
    assert set(roles.loc[roles.role=='test','cohort'])=={'RSD'}
    assert set(roles.loc[roles.role!='test','cohort'])=={'aggregated'}
    assert set(pred.id)==set(roles.loc[roles.role=='test','id'])
    measured=binary_metrics(pred.label_reentrance,pred.p_reentrance,result['threshold_from_calibration'])
    assert measured['f1']==pytest.approx(result['held_out_rsd_source']['f1'])
    rules=root/'source_rule_v1'
    rule_result=json.loads((rules/'results.json').read_text(encoding='utf-8'))
    assert rule_result['predictions_sha256']==fingerprint(rules/'predictions.csv')
    frame=read_contract_csv(rules/'predictions.csv')
    for cohort in ['aggregated','RSD']:
        subset=frame[frame.cohort==cohort]
        for name in ['call_then_any_write','call_then_mapping_write']:
            expected=rule_result['results'][cohort][name]
            from sklearn.metrics import f1_score, precision_score, recall_score
            assert len(subset)==expected['n']
            assert f1_score(subset.label_reentrance,subset[name])==pytest.approx(expected['f1'])
            assert precision_score(subset.label_reentrance,subset[name])==pytest.approx(expected['precision'])
            assert recall_score(subset.label_reentrance,subset[name])==pytest.approx(expected['recall'])


def test_independent_fuerst_source_benchmark_replays():
    import json
    from pathlib import Path
    from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef
    from scripts_b.protocols import fingerprint
    folder=Path(__file__).resolve().parents[1]/'experiments/fuerst_external_v1'
    result=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    assert result['protocol_sha256']==fingerprint(folder/'protocol.json')
    assert result['predictions_sha256']==fingerprint(folder/'predictions.csv')
    assert result['exclusions_sha256']==fingerprint(folder/'exclusions.csv')
    pred=read_contract_csv(folder/'predictions.csv')
    excluded=read_contract_csv(folder/'exclusions.csv')
    assert len(pred)+len(excluded)==result['total_source_files']==260
    assert len(pred)==result['retained']==180
    assert len(excluded)==result['excluded']==80
    assert set(excluded.reason)=={'ambiguous_possibly_label'}
    assert set(pred.id).isdisjoint(set(excluded.id))
    assert pred.label_reentrance.nunique()==2
    assert int(pred.label_reentrance.sum())==120
    for name in ['call_then_any_write','call_then_mapping_write']:
        expected=result['results'][name]
        assert f1_score(pred.label_reentrance,pred[name])==pytest.approx(expected['f1'])
        assert balanced_accuracy_score(pred.label_reentrance,pred[name])==pytest.approx(expected['balanced_accuracy'])
        assert matthews_corrcoef(pred.label_reentrance,pred[name])==pytest.approx(expected['matthews_corrcoef'])
    assert f1_score(pred.label_reentrance,[1]*len(pred))==pytest.approx(result['results']['all_positive']['f1'])


def test_scrubd_function_benchmark_replays():
    import json
    from pathlib import Path
    from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef
    from scripts_b.protocols import fingerprint
    folder=Path(__file__).resolve().parents[1]/'experiments/scrubd_functions_v1'
    report=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    inventory=json.loads((folder/'inventory.json').read_text(encoding='utf-8'))
    assert report['protocol_sha256']==fingerprint(folder/'protocol.json')
    assert report['inventory_sha256']==fingerprint(folder/'inventory.json')
    assert report['predictions_sha256']==fingerprint(folder/'cd_predictions.csv')
    for kind in ['SD','CD']:
        for key,suffix in [('cohort_sha256','cohort'),('exclusions_sha256','exclusions')]:
            assert inventory[kind][key]==fingerprint(folder/f'{kind.lower()}_{suffix}.csv')
    pred=read_contract_csv(folder/'cd_predictions.csv')
    assert len(pred)==739
    assert pred.label_reentrance.sum()==226
    for name in ['selected_model','lexical_mapping_rule']:
        observed=report['results'][name]
        assert f1_score(pred.label_reentrance,pred[name])==pytest.approx(observed['f1'])
        assert balanced_accuracy_score(pred.label_reentrance,pred[name])==pytest.approx(observed['balanced_accuracy'])
        assert matthews_corrcoef(pred.label_reentrance,pred[name])==pytest.approx(observed['matthews_corrcoef'])
    assert not report['promotion_gate_passed']


def test_scrubd_real_clone_disjoint_benchmark_replays():
    import json
    from pathlib import Path
    from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef
    from scripts_b.protocols import fingerprint
    folder=Path(__file__).resolve().parents[1]/'experiments/scrubd_real_v2'
    protocol=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    report=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    roles=read_contract_csv(folder/'roles.csv')
    pred=read_contract_csv(folder/'test_predictions.csv')
    assert protocol['roles_sha256']==report['roles_sha256']==fingerprint(folder/'roles.csv')
    assert report['protocol_sha256']==fingerprint(folder/'protocol.json')
    assert report['predictions_sha256']==fingerprint(folder/'test_predictions.csv')
    assert roles.groupby('clone_component').role.nunique().max()==1
    assert roles.role.value_counts().to_dict()=={'train':445,'calibration':147,'test':147}
    assert set(pred.id)==set(roles[roles.role=='test'].id)
    for name in ['selected_model','lexical_mapping_rule']:
        expected=report['results'][name]
        assert f1_score(pred.label_reentrance,pred[name])==pytest.approx(expected['f1'])
        assert balanced_accuracy_score(pred.label_reentrance,pred[name])==pytest.approx(expected['balanced_accuracy'])
        assert matthews_corrcoef(pred.label_reentrance,pred[name])==pytest.approx(expected['matthews_corrcoef'])
    assert not report['numeric_gate_passed']
    assert not report['external_confirmation']


def test_scrubd_research_model_scores_named_functions(tmp_path):
    import importlib
    screen_file=importlib.import_module('scripts.42_screen_scrubd_model').screen_file
    path=tmp_path/'sample.sol'
    path.write_text('contract Example { mapping(address => uint) balances; '
                    'function withdraw() public { balances[msg.sender] = 0; } }', encoding='utf-8')
    result=screen_file(path)
    assert len(result['functions'])==1
    assert result['functions'][0]['contract']=='Example'
    assert result['functions'][0]['function']=='withdraw'
    assert 0 <= result['functions'][0]['score'] <= 1
    assert 'no confirmed external generalization' in result['warning']


def test_cross_corpus_source_transfer_replays():
    import json
    from pathlib import Path
    from sklearn.metrics import f1_score, balanced_accuracy_score
    from scripts_b.protocols import fingerprint
    root=Path(__file__).resolve().parents[1]
    folder=root/'experiments/source_transfer_v1'
    report=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    inventory=json.loads((folder/'inventory.json').read_text(encoding='utf-8'))
    assert report['protocol_sha256']==fingerprint(folder/'protocol.json')
    assert report['inventory_sha256']==fingerprint(folder/'inventory.json')
    assert report['predictions_sha256']==fingerprint(folder/'predictions.csv')
    assert report['source_model_sha256']==fingerprint(root/'experiments/scrubd_real_v2/model.joblib')
    assert inventory['cohort_sha256']==fingerprint(folder/'cohort.csv')
    assert inventory['exclusions_sha256']==fingerprint(folder/'exclusions.csv')
    pred=read_contract_csv(folder/'predictions.csv')
    assert len(pred)==323 and set(pred.dataset)=={'fuerst','rsd'}
    for dataset,part in pred.groupby('dataset'):
        for name in ['selected_model','lexical_mapping_rule']:
            expected=report['results'][dataset][name]
            assert len(part)==expected['n']
            assert f1_score(part.label_reentrance,part[name])==pytest.approx(expected['f1'])
            assert balanced_accuracy_score(part.label_reentrance,part[name])==pytest.approx(expected['balanced_accuracy'])
    assert report['results']['rsd']['selected_model']['balanced_accuracy']<0.5


def test_sc_uee_overlap_audit_rejects_tiny_external_cohort():
    import json
    from pathlib import Path
    from scripts_b.protocols import fingerprint
    folder=Path(__file__).resolve().parents[1]/'experiments/sc_uee_external_v1'
    inventory=json.loads((folder/'inventory.json').read_text(encoding='utf-8'))
    retained=read_contract_csv(folder/'cohort.csv')
    excluded=read_contract_csv(folder/'exclusions.csv')
    assert inventory['cohort_sha256']==fingerprint(folder/'cohort.csv')
    assert inventory['exclusions_sha256']==fingerprint(folder/'exclusions.csv')
    assert len(retained)==10 and int(retained.label_reentrance.sum())==2
    assert len(excluded)==87 and len(retained)+len(excluded)==97
    assert inventory['exclusions_by_reason']=={
        'near_scrubd_training_function_clone':64,'exact_scrubd_source_overlap':23}


def test_identifier_ablation_replays_and_removes_names():
    import json
    from pathlib import Path
    from sklearn.metrics import precision_score, recall_score, balanced_accuracy_score
    from scripts_b.protocols import fingerprint
    from scripts_b.solidity_normalize import normalize
    folder=Path(__file__).resolve().parents[1]/'experiments/identifier_ablation_v3'
    report=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    assert report['protocol_sha256']==fingerprint(folder/'protocol.json')
    assert report['predictions_sha256']==fingerprint(folder/'predictions.csv')
    pred=read_contract_csv(folder/'predictions.csv')
    for dataset,part in pred.groupby('dataset'):
        expected=report['results'][dataset]
        assert len(part)==expected['n']
        assert precision_score(part.label_reentrance,part.decision,zero_division=0)==pytest.approx(expected['precision'])
        assert recall_score(part.label_reentrance,part.decision,zero_division=0)==pytest.approx(expected['recall'])
        assert balanced_accuracy_score(part.label_reentrance,part.decision)==pytest.approx(expected['balanced_accuracy'])
    source='// vulnerable\nfunction withdraw(uint amount) public { balances[msg.sender] = amount; }'
    normalized=normalize(source)
    assert 'vulnerable' not in normalized and 'withdraw' not in normalized
    assert 'balances' not in normalized and 'function' in normalized and 'sender' in normalized


def test_structural_model_diagnostic_replays():
    import json
    from pathlib import Path
    from sklearn.metrics import balanced_accuracy_score, recall_score
    from scripts_b.protocols import fingerprint
    folder=Path(__file__).resolve().parents[1]/'experiments/structure_diagnostic_v1'
    report=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    assert report['protocol_sha256']==fingerprint(folder/'protocol.json')
    assert report['predictions_sha256']==fingerprint(folder/'predictions.csv')
    pred=read_contract_csv(folder/'predictions.csv')
    for dataset,part in pred.groupby('dataset'):
        expected=report['results'][dataset]
        assert len(part)==expected['n']
        assert balanced_accuracy_score(part.label_reentrance,part.decision)==pytest.approx(expected['balanced_accuracy'])
        assert recall_score(part.label_reentrance,part.decision)==pytest.approx(expected['recall'])
    assert report['results']['fuerst']['false_negative']==80


def test_local_call_graph_follows_risky_helper_and_replays_benchmark():
    import json
    from pathlib import Path
    from sklearn.metrics import balanced_accuracy_score
    from scripts_b.call_graph_features import feature_rows
    from scripts_b.protocols import fingerprint
    source=(b'contract Example { mapping(address => uint) balances; '
            b'function helper() internal { msg.sender.call(""); } '
            b'function withdraw() public { helper(); balances[msg.sender] = 0; } }')
    rows={fn.name:vector for fn,vector in feature_rows(source)}
    assert rows['withdraw'][13]>=1  # local helper call
    assert rows['withdraw'][14]>=1  # helper contains an external call
    assert rows['withdraw'][17]>=1  # assignment follows the helper call
    folder=Path(__file__).resolve().parents[1]/'experiments/call_graph_v1'
    report=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    assert report['protocol_sha256']==fingerprint(folder/'protocol.json')
    assert report['predictions_sha256']==fingerprint(folder/'predictions.csv')
    pred=read_contract_csv(folder/'predictions.csv')
    for dataset,part in pred.groupby('dataset'):
        expected=report['results'][dataset]
        assert len(part)==expected['n']
        assert balanced_accuracy_score(part.label_reentrance,part.decision)==pytest.approx(expected['balanced_accuracy'])


def test_external_exposure_gate_replays_and_records_lost_cases():
    import json
    from pathlib import Path
    from sklearn.metrics import balanced_accuracy_score
    from scripts_b.protocols import fingerprint
    root=Path(__file__).resolve().parents[1]
    folder=root/'experiments/call_graph_gate_v2'
    report=json.loads((folder/'results.json').read_text(encoding='utf-8'))
    assert report['protocol_sha256']==fingerprint(folder/'protocol.json')
    assert report['predictions_sha256']==fingerprint(folder/'predictions.csv')
    assert report['original_predictions_sha256']==fingerprint(root/'experiments/call_graph_v1/predictions.csv')
    pred=read_contract_csv(folder/'predictions.csv')
    assert (pred.decision<=pred.original_decision).all()
    for dataset,part in pred.groupby('dataset'):
        expected=report['results'][dataset]
        assert len(part)==expected['n']
        assert balanced_accuracy_score(part.label_reentrance,part.decision)==pytest.approx(expected['balanced_accuracy'])
        removed=part[(part.original_decision==1)&(part.decision==0)]
        assert int((removed.label_reentrance==0).sum())==expected['false_alerts_removed']
        assert int((removed.label_reentrance==1).sum())==expected['true_positives_lost']
