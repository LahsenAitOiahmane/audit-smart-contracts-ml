"""Audit et reproduction du notebook Demir, cellules 18–29 (pas de la variante CV).

Backend Keras explicite. Le profil smoke vérifie seulement l'exécution et ne mesure
pas la reproduction de l'article. Le profil notebook conserve les paramètres publiés.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from scripts_b.protocols import fingerprint, save_json

REVISION='7a2f33943a65ef95852e7faf37c6a9d43b1a5eed'


def normalize(text):
    result=[]
    for word in text.split():
        if '0x' in word:continue
        for family in ['PUSH','SWAP','DUP','LOG']:
            if family in word:
                word=family;break
        result.append(word)
    return result


def reference_files():
    root=ROOT/'.tools/demir';root.mkdir(exist_ok=True)
    for name in ['final.csv','vectors_v2.kv','lstm_model.ipynb']:
        path=root/name
        if not path.exists():
            r=requests.get(f'https://raw.githubusercontent.com/miralab-ai/blockchain-vulnerability-detection/{REVISION}/{name}',timeout=60)
            r.raise_for_status();path.write_bytes(r.content)
    return root


def prepare(root):
    data=pd.read_csv(root/'final.csv').dropna().reset_index(drop=True)
    data=data[data['index']<=132].copy()
    # Le notebook utilise reviews[i] après filtrage, alors que les index ont des trous.
    # Itérer par position évite l'exception sans modifier les lignes sélectionnées.
    docs=[normalize(text) for text in data.contract_code.tolist()]
    labels=np.searchsorted(np.unique(data.vulnerability),data.vulnerability)
    train,test=train_test_split(np.arange(len(data)),test_size=.2,random_state=45)
    return data,docs,labels,{'train':train[23:],'val':train[:23],'test':test}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--profile',choices=['audit','smoke','notebook'],default='audit')
    ap.add_argument('--backend',choices=['torch','tensorflow'],default='torch');ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--compact-masked',action='store_true')
    ap.add_argument('--output')
    args=ap.parse_args()
    if args.profile=='notebook' and args.backend!='tensorflow':
        ap.error('Le profil notebook exige TensorFlow ; torch est réservé au test de démarrage, sans équivalence de masquage.')
    root=reference_files()
    from gensim.models import KeyedVectors
    vectors=KeyedVectors.load(str(root/'vectors_v2.kv'))
    data,docs,y,splits=prepare(root)
    hashes=[hashlib.sha256(' '.join(d).encode()).hexdigest() for d in docs]
    overlaps={f'{a}_{b}':len({hashes[i] for i in splits[a]} & {hashes[i] for i in splits[b]})
              for a,b in [('train','val'),('train','test'),('val','test')]}
    audit={'reference_revision':REVISION,'file_sha256':{p.name:fingerprint(p) for p in root.iterdir() if p.is_file()},
           'selected_rows':len(data),'label_counts':data.vulnerability.value_counts().to_dict(),
           'unique_normalized_contracts':len(set(hashes)),'opcode_overlap_counts':overlaps,
           'embedding_dimension':vectors.vector_size,'vocabulary_size':len(vectors),
           'masked_opcode_at_index_zero':vectors.index_to_key[0],
           'split_counts':{n:len(v) for n,v in splits.items()},
           'notebook_parameters':{'max_len':14638,'lstm_units':100,'batch_size':16,'epochs':10,
                                  'embedding_frozen':True,'mask_zero':True,'test_random_state':45},
           'corrections_for_execution':['Itération positionnelle après filtrage, sans modifier la sélection.',
                                       'Suppression de input_length, remplacé par Input de Keras 3.'],
           'limitations':['Le corpus séparé de 15 000 contrats pour entraîner Skip-Gram est absent du dépôt auteur.',
                          'Réutiliser les vecteurs fournis ne reproduit pas leur entraînement.',
                          'Les doublons du split original et le masquage de PUSH sont conservés pour ce diagnostic.',
                          'Le texte intégral IEEE reste inaccessible ; seul le notebook est directement reproductible.']}
    out=ROOT/args.output if args.output else ROOT/f'experiments/demir_{args.profile}'
    out.mkdir(parents=True,exist_ok=True)
    save_json(out/'audit.json',audit);print(json.dumps(audit,ensure_ascii=False,indent=2),flush=True)
    if args.profile=='audit':return
    os.environ['KERAS_BACKEND']=args.backend
    if args.backend=='torch':
        import torch
        torch.set_num_threads(2)
    else:
        os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
        os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
    import keras
    keras.utils.set_random_seed(args.seed)
    mask_check=None
    if args.backend=='tensorflow':
        from scripts_b.keras_reference import check_mask_invariance
        mask_check=check_mask_invariance(keras)
        save_json(out/'mask_check.json',mask_check)
        if not mask_check['passed']:
            raise RuntimeError('TensorFlow mask forward/gradient check failed')
        keras.utils.set_random_seed(args.seed)
    smoke=args.profile=='smoke';max_len=128 if smoke else 14638;epochs=1 if smoke else 10
    indices=[]
    for doc in docs:
        indices.append([vectors.key_to_index[word] for word in doc if word!='EXTCODEHASH'])
    x=keras.utils.pad_sequences(indices,maxlen=max_len,padding='post')
    selected={n:ids[:(32 if n=='train' else 16)] if smoke else ids for n,ids in splits.items()}
    model=keras.Sequential([keras.layers.Input((None if args.compact_masked else max_len,),dtype='int32'),
        keras.layers.Embedding(len(vectors),vectors.vector_size,weights=[vectors.vectors],mask_zero=True,trainable=False),
        keras.layers.Bidirectional(keras.layers.LSTM(100)),keras.layers.Dense(len(np.unique(y)),activation='softmax')])
    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    if args.compact_masked:
        if args.backend!='tensorflow' or not mask_check or not mask_check['passed']:
            raise ValueError('Compaction requires a verified TensorFlow mask')
        from scripts_b.keras_reference import compact_indices, train_compact
        history,evaluation=train_compact(keras,model,compact_indices(indices,max_len),y,selected,epochs,args.seed,out)
    else:
        fitted=model.fit(x[selected['train']],y[selected['train']],batch_size=16,epochs=epochs,
                         validation_data=(x[selected['val']],y[selected['val']]),verbose=2)
        history=fitted.history
        evaluation=model.evaluate(x[selected['test']],y[selected['test']],verbose=0,return_dict=True)
    result={'profile':args.profile,'backend':args.backend,'keras_version':keras.__version__,'seed':args.seed,
            'epochs':epochs,'max_len':max_len,'counts':{n:len(v) for n,v in selected.items()},
            'history':history,'evaluation':evaluation,'compact_masked':args.compact_masked,
            'mask_check':mask_check,
            'comparison_to_paper_allowed':False,
            'masking_equivalence_validated':bool(mask_check and mask_check['passed']),
            'reason':'Smoke tronqué ; backend torch sans équivalence de masquage validée' if smoke else 'Rejeu du notebook dans un environnement moderne ; corpus Op2Vec original absent et split contaminé.'}
    save_json(out/'execution.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
