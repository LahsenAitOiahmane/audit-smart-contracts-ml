import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scripts_b.protocols import SAFE_STATIC, validation_roles, threshold_on_calibration


def test_validation_roles_are_disjoint_stratified_and_deterministic():
    frame=pd.DataFrame({'id':[str(i) for i in range(120)],'label_reentrance':[i%2 for i in range(120)]})
    roles=validation_roles(frame)
    sets=[set(d.id) for d in roles.values()]
    assert set.union(*sets)==set(frame.id)
    assert all(not a&b for i,a in enumerate(sets) for b in sets[i+1:])
    assert all(d.label_reentrance.sum()==20 for d in roles.values())
    assert all(d.equals(validation_roles(frame)[n]) for n,d in roles.items())


def test_fusion_feature_allowlist_excludes_target_derivatives():
    assert set(SAFE_STATIC)=={'n_arithm','n_unchecked','n_access_control'}
    assert not set(SAFE_STATIC)&{'n_reentrance','n_detecteurs_total','severite_max'}


def test_calibration_threshold_uses_only_supplied_examples():
    y=np.array([0,0,1,1]); p=np.array([.1,.2,.7,.8])
    t=threshold_on_calibration(y,p)
    assert np.array_equal(p>=t,y)


def test_demir_normalization_preserves_reference_conventions():
    path=Path(__file__).resolve().parents[1]/'scripts/16_demir_reference.py'
    spec=importlib.util.spec_from_file_location('demir_reference',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert module.normalize('PUSH1 0x80 DUP3 SWAP2 LOG4 STOP')==['PUSH','DUP','SWAP','LOG','STOP']


def test_bilstm_accepts_extra_padding_beyond_batch_lengths():
    import torch
    from scripts_b.model import BiLSTMClassifier
    torch.manual_seed(42)
    model=BiLSTMClassifier(10,emb_dim=4,hidden_size=3,num_layers=1,num_classes=1,dropout=0).eval()
    with torch.inference_mode():
        short=model(torch.tensor([[2,3,0],[4,0,0]]),torch.tensor([2,1]))
        padded=model(torch.tensor([[2,3,0,0,0],[4,0,0,0,0]]),torch.tensor([2,1]))
    torch.testing.assert_close(short,padded)


def test_research_checkpoint_and_fusion_load_and_predict():
    import joblib
    from scripts_b.inference import load_checkpoint, predict_single
    root=Path(__file__).resolve().parents[1]
    ckpt,model=load_checkpoint(root/'experiments/hybrid_holdout_v3/bilstm.pt')
    result=predict_single(ckpt,model,['PUSH1','MSTORE','STOP'])
    bundle=joblib.load(root/'experiments/hybrid_holdout_v3/fusion.joblib')
    assert bundle['static_columns']==SAFE_STATIC
    features=np.array([[result['scores']['reentrance'],0,0,0]])
    p=bundle['model'].predict_proba(features)[0,1]
    assert 0<=p<=1
    assert 0<=bundle['threshold']<=1


def test_extended_exposure_recognizes_typed_calls_and_safe_mint():
    from scripts_b.external_exposure import exposure_rows
    source = b'''
    pragma solidity ^0.8.0;
    interface Remote { function ping() external; }
    contract Sample {
        Remote public remote;
        uint public count;
        function typedCall() public { remote.ping(); count += 1; }
        function callback() public { _safeMint(msg.sender, 1); count += 1; }
        function plain() public { count += 1; }
    }
    '''
    flags = {fn.name: exposed for fn, exposed in exposure_rows(source)
             if fn.contract == 'Sample'}
    assert flags == {'typedCall': True, 'callback': True, 'plain': False}
