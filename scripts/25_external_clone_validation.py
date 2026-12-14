"""Prepare the full available CGT SWC-107 corpus and exclude verified internal clones."""
import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts_b.csv_io import read_contract_csv
import requests
from scripts_b.clones import CloneIndex, strip_metadata, shingles
from scripts_b.opcodes import opcode_names
from scripts_b.protocols import save_json, fingerprint, binary_metrics, threshold_on_calibration

REVISION='f8cd72cf7fbbfebc809c454667eee271706a4b2b'
BASE=f'https://raw.githubusercontent.com/gsalzer/cgt/{REVISION}/'


def download(relative,path):
    if not path.exists():
        for attempt in range(4):
            try:
                response=requests.get(BASE+relative,timeout=(30,90))
                response.raise_for_status()
                temporary=path.with_suffix(path.suffix+'.part')
                temporary.write_bytes(response.content);temporary.replace(path)
                break
            except requests.RequestException:
                if attempt==3:raise
    return path.read_text(encoding='utf-8').strip()


def prepare():
    out=ROOT/'experiments/validation_v4/external'
    out.mkdir(parents=True,exist_ok=True)
    cache=ROOT/'.tools/cgt'
    text=download('consolidated.csv',cache/f'consolidated_{REVISION}.csv')
    frame=read_contract_csv(io.StringIO(text),sep=';')
    frame=frame[(frame.swc==107)&frame.fp_bytecode.notna()&frame.property_holds.isin(['t','f'])]
    conflicts=frame.groupby('fp_bytecode').property_holds.nunique()
    ambiguous=set(conflicts[conflicts>1].index)
    frame=frame[~frame.fp_bytecode.isin(ambiguous)].sort_values(['fp_bytecode','dataset','id']).drop_duplicates('fp_bytecode')
    internal=CloneIndex.load(ROOT/'.tools/validation_v4/clone_index.npz')
    print(f'Preparing {len(frame)} CGT bytecodes; no quotas or prediction-based selection',flush=True)
    def fetch(row):
        value=download(f'bytecode/{row.fp_bytecode}.hex',cache/f'{row.fp_bytecode}.hex').lower().removeprefix('0x')
        raw,removed=strip_metadata(bytes.fromhex(value))
        tokens=opcode_names(raw)
        return row,tokens,removed
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        candidates=list(pool.map(fetch,frame.itertuples(index=False)))
    docs={};rows=[];excluded=[]
    for i,(row,tokens,removed) in enumerate(candidates):
        if not tokens:
            excluded.append({'cgt_bytecode':row.fp_bytecode,'reason':'empty_clean_code','matched_internal_id':None})
            continue
        values=shingles(tokens)
        matches,_,_=internal.matches(values)
        if matches:
            excluded.append({'cgt_bytecode':row.fp_bytecode,'reason':'verified_internal_clone','matched_internal_id':matches[0][0]})
            continue
        text=' '.join(tokens);docs[row.fp_bytecode]=text
        rows.append({'id':row.fp_bytecode,'label_reentrance':int(row.property_holds=='t'),
                     'source':row.fp_sol,'dataset':row.dataset,'source_id':row.id,
                     'opcode_sha256':hashlib.sha256(text.encode()).hexdigest(),'metadata_removed':removed})
        if (i+1)%100==0:print(f'Checked {i+1}/{len(candidates)} external contracts',flush=True)
    cohort=pd.DataFrame(rows)
    exact_conflicts=cohort.groupby('opcode_sha256').label_reentrance.nunique()
    bad=set(exact_conflicts[exact_conflicts>1].index)
    for row in cohort[cohort.opcode_sha256.isin(bad)].itertuples():
        excluded.append({'cgt_bytecode':row.id,'reason':'conflicting_identical_input_labels','matched_internal_id':None})
    cohort=cohort[~cohort.opcode_sha256.isin(bad)]
    duplicates=cohort.duplicated('opcode_sha256',keep='first')
    for row in cohort[duplicates].itertuples():
        excluded.append({'cgt_bytecode':row.id,'reason':'duplicate_external_opcode_sequence','matched_internal_id':None})
    cohort=cohort[~duplicates].sort_values('id').reset_index(drop=True)
    if cohort.empty or cohort.label_reentrance.nunique()!=2:
        raise ValueError('Insufficient independent labels after clone exclusions; no performance claim allowed')
    parent={cid:cid for cid in cohort.id}
    def find(cid):
        while parent[cid]!=cid:
            parent[cid]=parent[parent[cid]];cid=parent[cid]
        return cid
    external=CloneIndex()
    for cid in cohort.id:
        values=shingles(docs[cid].split());matches,m,h=external.matches(values)
        for other,_ in matches:
            a,b=find(cid),find(other);parent[max(a,b)]=min(a,b)
        external.insert(cid,values,m,h)
    cohort['group']=[find(cid) for cid in cohort.id]
    cohort.to_csv(out/'cohort.csv',index=False,lineterminator='\n')
    pd.DataFrame(excluded,columns=['cgt_bytecode','reason','matched_internal_id']).to_csv(out/'exclusions.csv',index=False,lineterminator='\n')
    with gzip.open(ROOT/'.tools/validation_v4/external_corpus.json.gz','wt',encoding='utf-8',compresslevel=1) as stream:
        json.dump({cid:docs[cid] for cid in cohort.id},stream)
    summary={'cgt_revision':REVISION,'unique_bytecodes_before_clone_check':len(frame),'conflicting_bytecodes_removed':len(ambiguous),
             'retained':len(cohort),'positives':int(cohort.label_reentrance.sum()),'groups':cohort.group.nunique(),
             'exclusions':pd.Series([e['reason'] for e in excluded]).value_counts().to_dict(),
             'cohort_sha256':fingerprint(out/'cohort.csv'),'protocol_sha256':fingerprint(ROOT/'experiments/validation_v4/protocol.json'),
             'limitations':['Full available SWC-107 creation-bytecode subset, not a representative on-chain population.',
                            'LSH can miss clones; verified matches concern opcode 8-grams, not semantics.',
                            'CGT labels and Slither labels differ; distribution shift remains.',
                            'The corpus was used in earlier diagnostics; this is not a pristine blind benchmark.']}
    save_json(out/'cohort_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)


def evaluate():
    import joblib
    import torch
    import xgboost
    from sklearn.feature_extraction.text import CountVectorizer
    from xgboost import XGBClassifier
    from torch.nn.utils.rnn import pad_sequence
    from scripts_b.inference import load_checkpoint
    from scripts_b.model import encode_tokens
    root=ROOT/'experiments/validation_v4';out=root/'external'
    protocol=json.loads((root/'protocol.json').read_text())
    multi=json.loads((root/'multi_seed_summary.json').read_text())
    if multi['seeds']!=protocol['training_seeds']:raise ValueError('Incomplete seed campaign')
    cohort=read_contract_csv(out/'cohort.csv')
    metadata=json.loads((out/'cohort_summary.json').read_text())
    if fingerprint(out/'cohort.csv')!=metadata['cohort_sha256']:raise ValueError('External cohort changed')
    with gzip.open(ROOT/'.tools/validation_v4/external_corpus.json.gz','rt',encoding='utf-8') as stream:docs=json.load(stream)
    with gzip.open(ROOT/'.tools/validation_v4/corpus.json.gz','rt',encoding='utf-8') as stream:internal=json.load(stream)
    y=cohort.label_reentrance.to_numpy();torch.set_num_threads(4)
    results={};decisions={};pred=cohort[['id','group','label_reentrance']].copy()
    for seed in protocol['training_seeds']:
        checkpoint=root/f'seeds/seed_{seed}/bilstm.pt'
        ckpt,model=load_checkpoint(checkpoint)
        encoded=[torch.tensor(encode_tokens(docs[cid].split(),ckpt['vocab'],256)) for cid in cohort.id]
        probabilities=[]
        with torch.inference_mode():
            for i in range(0,len(encoded),64):
                batch=encoded[i:i+64];x=pad_sequence(batch,batch_first=True);n=torch.tensor([len(v) for v in batch])
                probabilities.extend(torch.sigmoid(model(x,n)).numpy().reshape(-1).tolist())
        p=np.array(probabilities);threshold=ckpt['thresholds']['reentrance'];name=f'bilstm_seed_{seed}'
        results[name]=binary_metrics(y,p,threshold);decisions[name]=p>=threshold;pred['p_'+name]=p
    train=read_contract_csv(root/'splits/train.csv');calibration=read_contract_csv(root/'splits/calibration.csv')
    vectorizer=CountVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,preprocessor=None,
                              ngram_range=(1,2),max_features=6000,min_df=3,dtype=np.float32)
    x=vectorizer.fit_transform([internal[cid] for cid in train.id])
    model=XGBClassifier(n_estimators=300,max_depth=6,learning_rate=.1,subsample=.9,colsample_bytree=.8,
                        tree_method='hist',eval_metric='logloss',scale_pos_weight=(1-train.label_reentrance.mean())/train.label_reentrance.mean(),n_jobs=4,random_state=42)
    model.fit(x,train.label_reentrance)
    pcal=model.predict_proba(vectorizer.transform([internal[cid] for cid in calibration.id]))[:,1]
    threshold=threshold_on_calibration(calibration.label_reentrance,pcal)
    p=model.predict_proba(vectorizer.transform([docs[cid] for cid in cohort.id]))[:,1]
    results['xgboost']=binary_metrics(y,p,threshold);decisions['xgboost']=p>=threshold;pred['p_xgboost']=p
    joblib.dump({'vectorizer':vectorizer,'model':model,'threshold':threshold},out/'xgboost.joblib')
    clusters=[np.where(cohort.group.to_numpy()==g)[0] for g in sorted(cohort.group.unique())]
    rng=np.random.default_rng(42);bootstrap={name:[] for name in decisions}
    from sklearn.metrics import f1_score
    for _ in range(1000):
        indices=np.concatenate([clusters[i] for i in rng.integers(0,len(clusters),len(clusters))])
        for name,decision in decisions.items():bootstrap[name].append(f1_score(y[indices],decision[indices],zero_division=0))
    for name in results:results[name]['clone_cluster_bootstrap_f1_95']=np.quantile(bootstrap[name],[.025,.975]).tolist()
    pred.to_csv(out/'predictions.csv',index=False,lineterminator='\n')
    save_json(out/'evaluation.json',{'results':results,'seeds':protocol['training_seeds'],'n':len(cohort),'groups':len(clusters),
        'xgboost_version':xgboost.__version__,'cohort_sha256':fingerprint(out/'cohort.csv'),
        'threshold_source':'Internal calibration, never external labels','scope':'Bi-LSTM and XGBoost only; no comparable static features for external hybrid fusion',
        'limitations':metadata['limitations']})
    print(json.dumps(results,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prepare-only',action='store_true');ap.add_argument('--evaluate-only',action='store_true');args=ap.parse_args()
    if args.prepare_only and args.evaluate_only:ap.error('Choose only one phase')
    if not args.evaluate_only:prepare()
    if not args.prepare_only:evaluate()


if __name__=='__main__':main()
