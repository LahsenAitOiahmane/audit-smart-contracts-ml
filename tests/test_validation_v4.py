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
