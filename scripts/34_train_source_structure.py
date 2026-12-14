"""Evaluate fixed lexical Solidity structure features on held-out RSD sources."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts_b.clones import CloneIndex, shingles
from scripts_b.csv_io import read_contract_csv
from scripts_b.protocols import binary_metrics, fingerprint, save_json, threshold_on_calibration
from scripts_b.source_structure import FEATURE_NAMES, features, remove_comments

OUT = ROOT / 'experiments/foscari_source_v1'
SOURCE = ROOT / '.tools/foscari'


def code_tokens(source):
    return re.findall(r'[A-Za-z_]\w*|\d+|[^\s]', remove_comments(source))


def main():
    protocol = json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    revision = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != protocol['source_revision']:
        raise ValueError('Foscari revision changed')
    rows, content, vectors, tokens = [], {}, {}, {}
    base = SOURCE/'benchmarks'
    for label, y in [('reentrant', 1), ('safe', 0)]:
        for path in sorted((base/'aggregated-benchmark/src'/label).glob('*.sol')):
            cid='agg/'+label+'/'+path.stem
            source=path.read_text(encoding='utf-8', errors='replace')
            content[cid]=source
            vectors[cid]=features(source)
            tokens[cid]=code_tokens(source)
            rows.append({'id':cid,'cohort':'aggregated','label_reentrance':y,
                         'family':path.stem,'source_sha256':hashlib.sha256(remove_comments(source).encode()).hexdigest()})
    bin_dirs={p.name for p in (base/'RSD/bins').iterdir() if p.is_dir()}
    source_stems={p.stem for p in (base/'RSD/src').glob('*.sol')}
    missing=sorted(bin_dirs-source_stems)
    unmatched_source=sorted(source_stems-bin_dirs)
    for path in sorted((base/'RSD/src').glob('*.sol')):
        if path.stem not in bin_dirs:
            continue
        y=1 if '_ree' in path.stem else 0 if '_safe' in path.stem else None
        if y is None:
            raise ValueError(path.name)
        cid='rsd/'+path.stem
        source=path.read_text(encoding='utf-8', errors='replace')
        content[cid]=source
        vectors[cid]=features(source)
        tokens[cid]=code_tokens(source)
        rows.append({'id':cid,'cohort':'RSD','label_reentrance':y,
                     'family':path.stem.split('_',1)[0],
                     'source_sha256':hashlib.sha256(remove_comments(source).encode()).hexdigest()})
    frame=pd.DataFrame(rows)
    dev=frame[frame.cohort=='aggregated'].copy()
    test=frame[frame.cohort=='RSD'].copy()
    conflicts=dev.groupby('source_sha256').label_reentrance.nunique()
    ambiguous=set(conflicts[conflicts>1].index)
    dev=dev[~dev.source_sha256.isin(ambiguous)].drop_duplicates('source_sha256').copy()
    test_hashes=set(test.source_sha256)
    exact_overlap=int(dev.source_sha256.isin(test_hashes).sum())
    dev=dev[~dev.source_sha256.isin(test_hashes)].reset_index(drop=True)
    index=CloneIndex()
    for cid in test.id:
        values=shingles(tokens[cid])
        matches, signature, digest=index.matches(values)
        index.insert(cid,values,signature,digest)
    keep=[];near_overlap=0
    for cid in dev.id:
        matches,_,_=index.matches(shingles(tokens[cid]))
        near_overlap+=bool(matches);keep.append(not matches)
    dev=dev.loc[keep].reset_index(drop=True)
    parent={cid:cid for cid in dev.id}
    def find(cid):
        while parent[cid]!=cid:
            parent[cid]=parent[parent[cid]]
            cid=parent[cid]
        return cid
    dev_index=CloneIndex()
    for cid in dev.id:
        values=shingles(tokens[cid])
        matches,signature,digest=dev_index.matches(values)
        for other,_ in matches:
            a,b=find(cid),find(other);parent[max(a,b)]=min(a,b)
        dev_index.insert(cid,values,signature,digest)
    dev['group']=[find(cid) for cid in dev.id]
    folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(
        dev,dev.label_reentrance,dev.group))
    selection=folds[0][1];calibration=folds[1][1]
    training=np.setdiff1d(np.arange(len(dev)),np.r_[selection,calibration])
    dev['role']='train';dev.loc[selection,'role']='selection';dev.loc[calibration,'role']='calibration'
    test['role']='test';test['group']=test.id
    roles=pd.concat([dev,test]).sort_values('id').reset_index(drop=True)
    if roles.groupby('group').role.nunique().max()!=1:
        raise ValueError('Group leakage')
    roles.to_csv(OUT/'roles.csv',index=False,lineterminator='\n')
    x=np.stack([vectors[cid] for cid in dev.id])
    xt=np.stack([vectors[cid] for cid in test.id])
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',
                                                             max_iter=1000,random_state=42))
    model.fit(x[training],dev.iloc[training].label_reentrance)
    psel=model.predict_proba(x[selection])[:,1]
    pcal=model.predict_proba(x[calibration])[:,1]
    threshold=threshold_on_calibration(dev.iloc[calibration].label_reentrance,pcal)
    ptest=model.predict_proba(xt)[:,1]
    y=test.label_reentrance.to_numpy()
    metrics=binary_metrics(y,ptest,threshold)
    tn,fp,fn,tp=confusion_matrix(y,ptest>=threshold,labels=[0,1]).ravel()
    metrics.update({'true_negative':int(tn),'false_positive':int(fp),
                    'false_negative':int(fn),'true_positive':int(tp)})
    pred=test[['id','family','label_reentrance','source_sha256']].copy()
    pred['p_reentrance']=ptest
    pred.to_csv(OUT/'test_predictions.csv',index=False,lineterminator='\n')
    baseline=read_contract_csv(ROOT/'experiments/foscari_train_v1/test_predictions.csv').set_index('id')
    matched=baseline.loc[test.id]
    baseline_report=json.loads((ROOT/'experiments/foscari_train_v1/results.json').read_text(encoding='utf-8'))
    prior=binary_metrics(y,matched.p_reentrance.to_numpy(),baseline_report['threshold_from_calibration'])
    joblib.dump({'model':model,'threshold':threshold,'features':FEATURE_NAMES},OUT/'model.joblib')
    result={'protocol_sha256':fingerprint(OUT/'protocol.json'),
            'roles_sha256':fingerprint(OUT/'roles.csv'),
            'test_predictions_sha256':fingerprint(OUT/'test_predictions.csv'),
            'source_revision':revision,'missing_rsd_source_scenarios':missing,
            'rsd_sources_without_matching_binary_folder':unmatched_source,
            'contradictory_aggregated_source_hash_groups_removed':len(ambiguous),
            'exact_test_overlaps_removed_from_development':exact_overlap,
            'near_test_clones_removed_from_development':near_overlap,
            'roles':{role:{'n':int((roles.role==role).sum()),
                           'positives':int(roles.loc[roles.role==role,'label_reentrance'].sum())}
                     for role in ['train','selection','calibration','test']},
            'features':FEATURE_NAMES,'selection_at_point5':binary_metrics(dev.iloc[selection].label_reentrance,psel,.5),
            'threshold_from_calibration':threshold,
            'calibration':binary_metrics(dev.iloc[calibration].label_reentrance,pcal,threshold),
            'held_out_rsd_source':metrics,'prior_bytecode_model_on_same_rsd_source_rows':prior,
            'limitations':['Lexical function and assignment proxy, not Solidity control-flow or data-flow proof.',
                           'RSD source availability is below the 154 binary scenarios.',
                           'RSD was previously inspected; this is exploratory, not historically blind.']}
    save_json(OUT/'results.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
