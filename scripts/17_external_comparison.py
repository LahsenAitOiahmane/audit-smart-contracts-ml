"""Évaluation externe élargie : 200 candidats par label, hors diagnostic initial.

Aucun seuil ou hyperparamètre n'est sélectionné sur les labels externes.
"""
import concurrent.futures
import hashlib
import io
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import joblib
import numpy as np
import pandas as pd
import requests
import torch
import xgboost
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from sklearn.feature_extraction.text import CountVectorizer
from xgboost import XGBClassifier
from scripts_b.corpus import documents
from scripts_b.inference import load_checkpoint
from scripts_b.model import encode_tokens
from scripts_b.opcodes import opcode_names
from scripts_b.protocols import binary_metrics, fingerprint, save_json, threshold_on_calibration
from torch.nn.utils.rnn import pad_sequence

REVISION='f8cd72cf7fbbfebc809c454667eee271706a4b2b'
BASE=f'https://raw.githubusercontent.com/gsalzer/cgt/{REVISION}/'


def download(relative,path):
    if not path.exists():
        session=requests.Session();session.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1)))
        response=session.get(BASE+relative,timeout=(20,90));response.raise_for_status();path.write_bytes(response.content)
    return path.read_text(encoding='utf-8').strip()


def candidates():
    cache=ROOT/'.tools/cgt';cache.mkdir(exist_ok=True)
    text=download('consolidated.csv',cache/f'consolidated_{REVISION}.csv')
    frame=pd.read_csv(io.StringIO(text),sep=';');frame=frame[(frame.swc==107)&frame.fp_bytecode.notna()]
    conflicts=frame.groupby('fp_bytecode').property_holds.nunique()
    frame=frame[~frame.fp_bytecode.isin(conflicts[conflicts>1].index)]
    frame=frame.sort_values(['fp_bytecode','dataset','id']).drop_duplicates('fp_bytecode')
    previous=set(pd.read_csv(ROOT/'predictions/cgt_reentrance_external.csv').cgt_bytecode)
    previous_ops=set()
    for cid in previous:
        raw=download(f'bytecode/{cid}.hex',cache/f'{cid}.hex').lower().removeprefix('0x')
        previous_ops.add(hashlib.sha256(' '.join(opcode_names(bytes.fromhex(raw))).encode()).hexdigest())
    frame=frame[~frame.fp_bytecode.isin(previous)]
    frame=pd.concat([g.sample(n=min(200,len(g)),random_state=42) for _,g in frame.groupby('property_holds')])
    manifest=json.loads((ROOT/'.tools/restoration_manifest.json').read_text(encoding='utf-8'))
    known_ids=set(manifest['opcode_hashes']);known_ops=set(manifest['opcode_hashes'].values())
    def fetch(row):
        raw=download(f'bytecode/{row.fp_bytecode}.hex',cache/f'{row.fp_bytecode}.hex').lower().removeprefix('0x')
        tokens=opcode_names(bytes.fromhex(raw));text=' '.join(tokens)
        return {'cgt_bytecode':row.fp_bytecode,'cgt_source':row.fp_sol,'dataset':row.dataset,'source_id':row.id,
                'label_reentrance':int(row.property_holds=='t'),'bytecode_sha256':hashlib.sha256(raw.encode()).hexdigest(),
                'opcode_sha256':hashlib.sha256(text.encode()).hexdigest(),'opcodes':text}
    print(f'Téléchargement de {len(frame)} candidats CGT hors diagnostic initial',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(fetch,frame.itertuples(index=False)))
    frame=pd.DataFrame(rows);sampled=len(frame)
    frame=frame[~frame.bytecode_sha256.isin(known_ids)&~frame.opcode_sha256.isin(known_ops | previous_ops)]
    conflicts=frame.groupby('opcode_sha256').label_reentrance.nunique()
    frame=frame[~frame.opcode_sha256.isin(conflicts[conflicts>1].index)]
    frame=frame.sort_values('cgt_bytecode').drop_duplicates('opcode_sha256').reset_index(drop=True)
    return frame,{'sampled':sampled,'excluded':sampled-len(frame),'previous_diagnostic_excluded':len(previous)}


@torch.inference_mode()
def deep_predictions(checkpoint,docs):
    ckpt,model=load_checkpoint(checkpoint);encoded=[torch.tensor(encode_tokens(d.split(),ckpt['vocab'],256)) for d in docs]
    result=[]
    for i in range(0,len(encoded),64):
        batch=encoded[i:i+64];p=torch.sigmoid(model(pad_sequence(batch,batch_first=True),torch.tensor([len(x) for x in batch])))
        result.extend(p.numpy().reshape(-1).tolist())
    return np.array(result),float(ckpt['thresholds']['reentrance'])


def main():
    torch.set_num_threads(4);out=ROOT/'experiments/cgt_extended_v3';out.mkdir(parents=True,exist_ok=True)
    frame,counts=candidates();frame.drop(columns='opcodes').to_csv(out/'cohort.csv',index=False)
    y=frame.label_reentrance.to_numpy();results={};pred=frame.drop(columns='opcodes').copy()
    for name,path in [('bilstm_original',ROOT/'models/bilstm_reentrance.pt'),('bilstm_holdout_v3',ROOT/'experiments/hybrid_holdout_v3/bilstm.pt')]:
        if path.exists():
            p,threshold=deep_predictions(path,frame.opcodes);results[name]=binary_metrics(y,p,threshold);pred[f'p_{name}']=p
    print('Entraînement XGBoost sur train interne uniquement',flush=True)
    train=pd.read_csv(ROOT/'data/splits/train.csv');val=pd.read_csv(ROOT/'data/splits/val.csv')
    vectorizer=CountVectorizer(tokenizer=str.split,token_pattern=None,preprocessor=None,lowercase=False,
                              ngram_range=(1,2),max_features=6000,min_df=3,dtype=np.float32)
    x=vectorizer.fit_transform(documents(train));xval=vectorizer.transform(documents(val))
    model=XGBClassifier(n_estimators=300,max_depth=6,learning_rate=.1,subsample=.9,colsample_bytree=.8,
                        tree_method='hist',eval_metric='logloss',scale_pos_weight=(1-train.label_reentrance.mean())/train.label_reentrance.mean(),n_jobs=4,random_state=42)
    model.fit(x,train.label_reentrance);threshold=threshold_on_calibration(val.label_reentrance,model.predict_proba(xval)[:,1])
    p=model.predict_proba(vectorizer.transform(frame.opcodes))[:,1];results['xgboost']=binary_metrics(y,p,threshold);pred['p_xgboost']=p
    joblib.dump({'vectorizer':vectorizer,'model':model,'threshold':threshold},out/'xgboost.joblib')
    pred.to_csv(out/'predictions.csv',index=False)
    save_json(out/'summary.json',{'cgt_revision':REVISION,'counts':counts,'results':results,
        'cohort_sha256':fingerprint(out/'cohort.csv'),'threshold_source':'Validation interne ; jamais CGT',
        'xgboost_version':xgboost.__version__,
        'xgboost_parameters':{k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in model.get_params().items()},
        'xgboost_validation':binary_metrics(val.label_reentrance,model.predict_proba(xval)[:,1],threshold),
        'train_sha256':fingerprint(ROOT/'data/splits/train.csv'),
        'limitations':['Échantillon à quotas ; ne représente pas la prévalence réelle.',
                       'SWC-107 et groupe Slither non équivalents ; bytecode de création CGT.',
                       'Clones proches non contrôlés ; seuls les doublons exacts sont exclus.',
                       'La fusion ne peut être évaluée sans features statiques comparables.',
                       'Les labels proviennent des évaluations manuelles consolidées de CGT, pas de nos propres audits.']})
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
