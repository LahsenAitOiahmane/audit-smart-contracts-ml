"""Exploratory lexical reentrancy screening rules on verified Solidity sources."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import FEATURE_NAMES, features

SOURCE=ROOT/'.tools/foscari/benchmarks'
OUT=ROOT/'experiments/source_rule_v1'


def metrics(frame, decision):
    y=frame.label_reentrance.to_numpy()
    tn,fp,fn,tp=confusion_matrix(y,decision,labels=[0,1]).ravel()
    return {'n':len(y),'positives':int(y.sum()),'true_negative':int(tn),
            'false_positive':int(fp),'false_negative':int(fn),'true_positive':int(tp),
            'precision':float(precision_score(y,decision,zero_division=0)),
            'recall':float(recall_score(y,decision,zero_division=0)),
            'f1':float(f1_score(y,decision,zero_division=0))}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    revision=subprocess.check_output(['git','-C',str(ROOT/'.tools/foscari'),'rev-parse','HEAD'],text=True).strip()
    if revision!='d7c9496121931cff7c55b2047d18fb048fefe2cb':
        raise ValueError('Foscari source revision changed')
    rows=[]
    for label,y in [('reentrant',1),('safe',0)]:
        for path in sorted((SOURCE/'aggregated-benchmark/src'/label).glob('*.sol')):
            value=path.read_bytes()
            vector=features(value.decode('utf-8',errors='replace'))
            rows.append({'id':'agg/'+label+'/'+path.stem,'cohort':'aggregated',
                         'family':path.stem,'label_reentrance':y,
                         'source_sha256':hashlib.sha256(value).hexdigest(),
                         'call_then_any_write':bool(vector[6]),
                         'call_then_mapping_write':bool(vector[8])})
    for path in sorted((SOURCE/'RSD/src').glob('*.sol')):
        y=1 if '_ree' in path.stem else 0 if '_safe' in path.stem else None
        if y is None:raise ValueError(path)
        value=path.read_bytes()
        vector=features(value.decode('utf-8',errors='replace'))
        rows.append({'id':'rsd/'+path.stem,'cohort':'RSD',
                     'family':path.stem.split('_',1)[0], 'label_reentrance':y,
                     'source_sha256':hashlib.sha256(value).hexdigest(),
                     'call_then_any_write':bool(vector[6]),
                     'call_then_mapping_write':bool(vector[8])})
    frame=pd.DataFrame(rows).sort_values('id').reset_index(drop=True)
    if sum(frame.cohort=='aggregated')!=432 or sum(frame.cohort=='RSD')!=143:
        raise ValueError('Unexpected source counts')
    frame.to_csv(OUT/'predictions.csv',index=False,lineterminator='\n')
    results={}
    for cohort in ['aggregated','RSD']:
        subset=frame[frame.cohort==cohort]
        results[cohort]={name:metrics(subset,subset[name].to_numpy())
                         for name in ['call_then_any_write','call_then_mapping_write']}
    rsd=frame[frame.cohort=='RSD'].reset_index(drop=True)
    rng=np.random.default_rng(42)
    groups=[np.flatnonzero(rsd.family.to_numpy()==family) for family in sorted(rsd.family.unique())]
    for name in ['call_then_any_write','call_then_mapping_write']:
        scores=[]
        y=rsd.label_reentrance.to_numpy()
        decision=rsd[name].to_numpy()
        for _ in range(1000):
            sample=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
            scores.append(f1_score(y[sample],decision[sample],zero_division=0))
        results['RSD'][name]['family_bootstrap_f1_95']=np.quantile(scores,[.025,.975]).tolist()
    source_model=pd.read_csv(ROOT/'experiments/foscari_source_v1/test_predictions.csv',dtype={'id':str})
    comparable=rsd[rsd.id.isin(source_model.id)]
    results['RSD_common_141']={name:metrics(comparable,comparable[name].to_numpy())
                                for name in ['call_then_any_write','call_then_mapping_write']}
    save_json(OUT/'results.json',{
        'predictions_sha256':fingerprint(OUT/'predictions.csv'),
        'source_revision':'d7c9496121931cff7c55b2047d18fb048fefe2cb',
        'rule_definitions':{
            'call_then_any_write':'same function has external call before an assignment',
            'call_then_mapping_write':'same function has external call before indexed assignment to a declared mapping'},
        'results':results,
        'limitations':['Exploratory rule: its pattern was inspected against RSD examples before this full benchmark.',
                       'Regex-based lexical proxy does not resolve control flow, reentrancy guards, reachability or call targets.',
                       'RSD source set contains 143 files; source ML comparison is limited to its 141 matched binaries.',
                       'Do not treat a positive or negative signal as an audit verdict.']})
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
