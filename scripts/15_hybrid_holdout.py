"""Train -> sélection -> méta-entraînement -> calibration -> test, ensembles disjoints.

Le Bi-LSTM est réentraîné : son early stopping ne voit ni meta_fit ni calibration.
La fusion utilise trois compteurs hors cible, jamais sévérité/total/réentrance.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
import pandas as pd
from scripts_b.csv_io import read_contract_csv
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, TensorDataset
from scripts_b.model import BiLSTMClassifier, build_vocab, encode_tokens
from scripts_b.corpus import documents
from scripts_b.efficient_training import HomogeneousBiLSTM, FullLengthBatchSampler
from scripts_b.protocols import SAFE_STATIC, binary_metrics, validation_roles, threshold_on_calibration, save_json, fingerprint, paired_f1_gain


def prepare(frame, vocab, max_len, corpus=None):
    docs = [corpus[cid] for cid in frame.id] if corpus is not None else documents(frame)
    sequences = [torch.tensor(encode_tokens(doc.split(), vocab, max_len)) for doc in docs]
    x = pad_sequence(sequences, batch_first=True)
    return TensorDataset(x, torch.tensor([len(s) for s in sequences]), torch.tensor(frame.label_reentrance.to_numpy(), dtype=torch.float32))


@torch.inference_mode()
def probabilities(model, dataset):
    model.eval()
    return np.concatenate([torch.sigmoid(model(x, n)).numpy() for x, n, _ in DataLoader(dataset, batch_size=128)])


def main(argv=None):
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=3); ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--split-seed',type=int,default=42)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--output',default='experiments/hybrid_holdout_v3')
    ap.add_argument('--roles-dir')
    ap.add_argument('--corpus-cache')
    ap.add_argument('--efficient',action='store_true')
    ap.add_argument('--protocol')
    args=ap.parse_args(argv)
    if args.epochs < 1 or args.threads < 1:
        ap.error('epochs and threads must be positive')
    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(args.threads)
    out=ROOT/args.output; out.mkdir(parents=True,exist_ok=True)
    if args.roles_dir:
        frames={n:read_contract_csv(ROOT/args.roles_dir/f'{n}.csv') for n in ['train','base_selection','meta_fit','calibration','test']}
        assigned=pd.concat([d[['group']].assign(role=n) for n,d in frames.items()])
        assert assigned.groupby('group').role.nunique().max()==1, 'Clone group crosses roles'
    else:
        frames={n:read_contract_csv(ROOT/f'data/splits/{n}.csv') for n in ['train','val','test']}
        roles=validation_roles(frames.pop('val'),args.split_seed); frames.update(roles)
    corpus=None
    if args.corpus_cache:
        with gzip.open(ROOT/args.corpus_cache,'rt',encoding='utf-8') as stream:
            corpus=json.load(stream)
    sets=[set(d.id) for d in frames.values()]
    assert all(not a.intersection(b) for i,a in enumerate(sets) for b in sets[i+1:])
    assignment=pd.concat([d[['id']].assign(role=n) for n,d in frames.items()]); assignment.to_csv(out/'roles.csv',index=False)
    print('Préparation du vocabulaire train et des séquences',flush=True)
    train_docs=[corpus[cid] for cid in frames['train'].id] if corpus is not None else documents(frames['train'])
    vocab=build_vocab([d.split() for d in train_docs])
    datasets={n:prepare(d,vocab,256,corpus) for n,d in frames.items()}
    config={'emb_dim':64,'hidden_size':96,'num_layers':1,'num_classes':1,'dropout':.3,'max_len':256,'names':['reentrance'],'task':'reentrance'}
    config['implementation']='equal_length_dense' if args.efficient else 'packed'
    cls=HomogeneousBiLSTM if args.efficient else BiLSTMClassifier
    model=cls(len(vocab),**{k:config[k] for k in ['emb_dim','hidden_size','num_layers','num_classes','dropout']})
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    y=frames['train'].label_reentrance.to_numpy(); loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y)-y.sum())/y.sum()]))
    loader=(DataLoader(datasets['train'],batch_sampler=FullLengthBatchSampler(datasets['train'].tensors[1],64,args.seed))
            if args.efficient else DataLoader(datasets['train'],batch_size=64,shuffle=True))
    best=-1; history=[]; start=time.perf_counter()
    for epoch in range(args.epochs):
        model.train(); total=0
        for x,n,y in loader:
            optimizer.zero_grad();loss=loss_fn(model(x,n),y);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();total+=float(loss.detach())*len(y)
        p=probabilities(model,datasets['base_selection']); score=binary_metrics(frames['base_selection'].label_reentrance,p,.5)['f1']
        history.append({'epoch':epoch+1,'loss':total/len(datasets['train']),'selection_f1':score})
        print(history[-1],flush=True)
        if score>best:
            best=score;state={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    static=read_contract_csv(ROOT/'static/static_features.csv').set_index('id')
    probs={n:probabilities(model,ds) for n,ds in datasets.items() if n!='train'}
    xs={n:static.loc[d.id,SAFE_STATIC].to_numpy(float) for n,d in frames.items() if n!='train'}
    ys={n:d.label_reentrance.to_numpy() for n,d in frames.items()}
    fusion=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=args.seed))
    static_only=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=args.seed))
    fusion.fit(np.column_stack([probs['meta_fit'],xs['meta_fit']]),ys['meta_fit']);static_only.fit(xs['meta_fit'],ys['meta_fit'])
    results={}; thresholds={}; decisions={}
    for name in ['bilstm','static_only','hybrid']:
        def p_for(role):
            if name=='bilstm': return probs[role]
            if name=='static_only': return static_only.predict_proba(xs[role])[:,1]
            return fusion.predict_proba(np.column_stack([probs[role],xs[role]]))[:,1]
        threshold=threshold_on_calibration(ys['calibration'],p_for('calibration'));thresholds[name]=threshold
        results[name]={r:binary_metrics(ys[r],p_for(r),threshold) for r in ['calibration','test']}
        decisions[name]=p_for('test')>=threshold
        pd.DataFrame({'id':frames['test'].id,'p_reentrance':p_for('test')}).to_csv(out/f'{name}_test.csv',index=False)
    ckpt={'config':config,'state_dict':state,'vocab':vocab,'thresholds':{'reentrance':thresholds['bilstm']}}
    torch.save(ckpt,out/'bilstm.pt');joblib.dump({'model':fusion,'static_columns':SAFE_STATIC,'threshold':thresholds['hybrid']},out/'fusion.joblib')
    summary={'seed':args.seed,'split_seed':args.split_seed,'epochs':args.epochs,'history':history,'role_counts':{n:len(d) for n,d in frames.items()},
             'protocol_sha256':fingerprint(ROOT/args.protocol) if args.protocol else None,
             'implementation':config['implementation'],'roles_dir':args.roles_dir,'corpus_cache':args.corpus_cache,
             'static_columns':SAFE_STATIC,'results':results,'elapsed_s':time.perf_counter()-start,
             'split_hashes':{n:fingerprint(ROOT/args.roles_dir/f'{n}.csv') for n in frames} if args.roles_dir else
                             {n:fingerprint(ROOT/f'data/splits/{n}.csv') for n in ['train','val','test']},
             'limitations':['Labels et compteurs hors cible restent issus de Slither.', 'Test historique déjà consulté : expérience exploratoire, pas nouveau test aveugle.', 'Une exécution ne mesure pas la variance entre seeds.',
                             'Clones contrôlés par heuristique de groupes ; des faux négatifs de LSH restent possibles.' if args.roles_dir else 'Clones proches non contrôlés.']}
    save_json(out/'summary.json',summary)
    save_json(out/'paired_gain.json',paired_f1_gain(ys['test'],decisions['bilstm'],decisions['hybrid'],seed=args.seed))
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
