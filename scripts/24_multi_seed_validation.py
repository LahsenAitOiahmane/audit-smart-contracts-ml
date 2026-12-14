"""Execute all predeclared seeds on the same group-disjoint roles; report every seed."""
import json
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts_b.csv_io import read_contract_csv
from sklearn.metrics import f1_score
from scripts_b.protocols import fingerprint, save_json


def main():
    root=ROOT/'experiments/validation_v4'
    protocol_path=root/'protocol.json'
    protocol=json.loads(protocol_path.read_text())
    digest=fingerprint(protocol_path)
    groups=json.loads((root/'groups_summary.json').read_text())
    if groups['protocol_sha256']!=digest:
        raise ValueError('Regenerate clone groups after a protocol change')
    summaries=[]
    for seed in protocol['training_seeds']:
        output=root/'seeds'/f'seed_{seed}'
        path=output/'summary.json'
        if path.exists():
            summary=json.loads(path.read_text())
            if summary.get('protocol_sha256')!=digest or summary['seed']!=seed:
                raise ValueError(f'Existing seed {seed} belongs to a different protocol')
        else:
            command=[sys.executable,str(ROOT/'scripts/15_hybrid_holdout.py'),
                     '--seed',str(seed),'--split-seed',str(protocol['split_seed']),
                     '--epochs',str(protocol['epochs']),'--efficient','--threads','4',
                     '--roles-dir','experiments/validation_v4/splits',
                     '--corpus-cache','.tools/validation_v4/corpus.json.gz',
                     '--protocol','experiments/validation_v4/protocol.json',
                     '--output',str(output)]
            print(f'Start seed {seed}',flush=True)
            subprocess.run(command,check=True,cwd=ROOT)
            summary=json.loads(path.read_text())
        if summary['epochs']!=protocol['epochs'] or summary['split_seed']!=protocol['split_seed']:
            raise ValueError('Experiment settings differ from the protocol')
        summaries.append(summary)
    expected=protocol['training_seeds']
    if [s['seed'] for s in summaries]!=expected:
        raise ValueError('Missing or reordered seeds')
    rows=[]
    for summary in summaries:
        for model in ['bilstm','static_only','hybrid']:
            rows.append({'seed':summary['seed'],'model':model,**summary['results'][model]['test']})
    frame=pd.DataFrame(rows)
    frame.to_csv(root/'multi_seed_metrics.csv',index=False,lineterminator='\n')
    aggregate={}
    for model in ['bilstm','static_only','hybrid']:
        selected=frame[frame.model==model]
        aggregate[model]={name:{'mean':float(selected[name].mean()),'sample_std':float(selected[name].std(ddof=1))}
                          for name in ['f1','precision','recall','roc_auc','average_precision']}
    test=read_contract_csv(root/'splits/test.csv')
    y=test.label_reentrance.to_numpy()
    predictions={}
    for summary in summaries:
        seed=summary['seed'];predictions[seed]={}
        for model in ['bilstm','hybrid']:
            pred=read_contract_csv(root/f'seeds/seed_{seed}/{model}_test.csv')
            if pred.id.tolist()!=test.id.tolist():raise ValueError('Prediction IDs do not align')
            predictions[seed][model]=pred.p_reentrance.to_numpy()>=summary['results'][model]['test']['threshold']
    clusters=[np.where(test.group.to_numpy()==g)[0] for g in sorted(test.group.unique())]
    rng=np.random.default_rng(42);bootstrap=[]
    for _ in range(1000):
        indices=np.concatenate([clusters[i] for i in rng.integers(0,len(clusters),len(clusters))])
        seeds=rng.choice(expected,size=len(expected),replace=True)
        deltas=[]
        for seed in seeds:
            p=predictions[int(seed)]
            deltas.append(f1_score(y[indices],p['hybrid'][indices],zero_division=0)-f1_score(y[indices],p['bilstm'][indices],zero_division=0))
        bootstrap.append(float(np.mean(deltas)))
    gains=[s['results']['hybrid']['test']['f1']-s['results']['bilstm']['test']['f1'] for s in summaries]
    result={'protocol_sha256':digest,'seeds':expected,'n_test':len(test),'n_test_groups':len(clusters),
            'aggregate':aggregate,'gain_per_seed':dict(zip(map(str,expected),gains)),
            'mean_gain_f1':float(np.mean(gains)),'hierarchical_bootstrap_95':np.quantile(bootstrap,[.025,.975]).tolist(),
            'bootstrap':'1000 paired resamples of seeds and clone groups, seed 42',
            'limitations':['Only three seeds; estimates of variance are imprecise.',
                           'Groups rely on approximate clone retrieval and opcode similarity.',
                           'Labels originate in Slither; this is not independent ground truth.',
                           'The underlying corpus was examined previously; this is exploratory validation.']}
    save_json(root/'multi_seed_summary.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
