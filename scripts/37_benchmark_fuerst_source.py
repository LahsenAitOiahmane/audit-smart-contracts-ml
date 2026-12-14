"""Evaluate frozen source screening rules on Fürst's separate handmade dataset."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score

from scripts_b.clones import CloneIndex, shingles
from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import features, remove_comments

OUT=ROOT/'experiments/fuerst_external_v1'


def tokens(source):
    return re.findall(r'[A-Za-z_]\w*|\d+|[^\s]', remove_comments(source))


def metrics(y,decision):
    tn,fp,fn,tp=confusion_matrix(y,decision,labels=[0,1]).ravel()
    return {'n':len(y),'positives':int(sum(y)),
            'true_negative':int(tn),'false_positive':int(fp),
            'false_negative':int(fn),'true_positive':int(tp),
            'precision':float(precision_score(y,decision,zero_division=0)),
            'recall':float(recall_score(y,decision,zero_division=0)),
            'f1':float(f1_score(y,decision,zero_division=0)),
            'balanced_accuracy':float(balanced_accuracy_score(y,decision)),
            'matthews_corrcoef':float(matthews_corrcoef(y,decision))}


def main():
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    source=ROOT/'.tools/fuerst'
    revision=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if revision!=protocol['source_revision']:
        raise ValueError('Fürst revision differs from frozen protocol')
    foscari=ROOT/'.tools/foscari/benchmarks'
    index=CloneIndex();exact=set()
    roots=[foscari/'aggregated-benchmark/src',foscari/'RSD/src']
    for root in roots:
        for path in sorted(root.rglob('*.sol')):
            text=path.read_text(encoding='utf-8',errors='replace')
            norm=''.join(remove_comments(text).split())
            exact.add(hashlib.sha256(norm.encode()).hexdigest())
            values=shingles(tokens(text))
            key=str(path.relative_to(foscari))
            index.insert(key,values)
    rows=[];excluded=[]
    for path in sorted(source.rglob('*.sol')):
        parts=path.relative_to(source).parts
        if len(parts)<4:raise ValueError(path)
        status=parts[2]
        if status=='Possibly':
            excluded.append({'id':str(path.relative_to(source)).replace('\\','/'),
                             'reason':'ambiguous_possibly_label'})
            continue
        if status not in ['Reentrant','No']:
            raise ValueError(f'Unexpected label folder: {path}')
        text=path.read_text(encoding='utf-8',errors='replace')
        norm=''.join(remove_comments(text).split())
        cid=str(path.relative_to(source)).replace('\\','/')
        if hashlib.sha256(norm.encode()).hexdigest() in exact:
            excluded.append({'id':cid,'reason':'exact_foscari_source_overlap'})
            continue
        matches,_,_=index.matches(shingles(tokens(text)))
        if matches:
            excluded.append({'id':cid,'reason':'verified_foscari_near_clone'})
            continue
        v=features(text)
        rows.append({'id':cid,'category':parts[0],'compiler_family':parts[1],
                     'template':'/'.join((parts[0],)+parts[2:]),
                     'label_reentrance':int(status=='Reentrant'),
                     'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                     'call_then_any_write':bool(v[6]),
                     'call_then_mapping_write':bool(v[8])})
    frame=pd.DataFrame(rows).sort_values('id').reset_index(drop=True)
    excluded=pd.DataFrame(excluded,columns=['id','reason']).sort_values('id').reset_index(drop=True)
    if len(frame)+len(excluded)!=260 or frame.empty or frame.label_reentrance.nunique()!=2:
        raise ValueError('Unexpected eligible Fürst cohort')
    frame.to_csv(OUT/'predictions.csv',index=False,lineterminator='\n')
    excluded.to_csv(OUT/'exclusions.csv',index=False,lineterminator='\n')
    y=frame.label_reentrance.to_numpy()
    results={name:metrics(y,frame[name].to_numpy())
             for name in ['call_then_any_write','call_then_mapping_write']}
    results['all_positive']=metrics(y,np.ones(len(y),dtype=bool))
    by_category=[]
    for category,subset in frame.groupby('category'):
        labels=subset.label_reentrance.to_numpy()
        by_category.append({'category':category,
                            'mapping_rule':metrics(labels,subset.call_then_mapping_write.to_numpy())})
    rng=np.random.default_rng(42)
    clusters=[np.flatnonzero(frame.template.to_numpy()==group) for group in sorted(frame.template.unique())]
    for name in ['call_then_any_write','call_then_mapping_write']:
        decision=frame[name].to_numpy()
        scores=[]
        for _ in range(1000):
            sample=np.concatenate([clusters[i] for i in rng.integers(0,len(clusters),len(clusters))])
            scores.append(f1_score(y[sample],decision[sample],zero_division=0))
        results[name]['template_bootstrap_f1_95']=np.quantile(scores,[.025,.975]).tolist()
    result={'source_revision':revision,'protocol_sha256':fingerprint(OUT/'protocol.json'),
            'predictions_sha256':fingerprint(OUT/'predictions.csv'),
            'exclusions_sha256':fingerprint(OUT/'exclusions.csv'),
            'total_source_files':260,'retained':len(frame),'excluded':len(excluded),
            'exclusions_by_reason':excluded.reason.value_counts().to_dict(),
            'template_groups':len(clusters),'results':results,'by_category':by_category,
            'limitations':['Possibly is an ambiguous category and excluded from binary scoring.',
                           'Template variants across Solidity versions are correlated; uncertainty is grouped.',
                           'Source rules are lexical and do not establish exploitability or reachability.',
                           'The rule was inspected on another benchmark before this evaluation.']}
    save_json(OUT/'results.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
