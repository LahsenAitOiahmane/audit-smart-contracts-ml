"""Independently recompute full-test accuracy from the saved Keras reference model."""
import importlib.util
import json
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['KERAS_BACKEND']='tensorflow'
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')


def main():
    import keras
    import numpy as np
    import pandas as pd
    from gensim.models import KeyedVectors
    from scripts_b.keras_reference import compact_indices
    from scripts_b.protocols import fingerprint,save_json
    spec=importlib.util.spec_from_file_location('reference_runner',ROOT/'scripts/16_demir_reference.py')
    reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
    root=ROOT/'experiments/validation_v4/reference'
    result=json.loads((root/'execution.json').read_text())
    if result['epochs']!=10 or result['profile']!='notebook':raise ValueError('Incomplete reference replay')
    vectors=KeyedVectors.load(str(ROOT/'.tools/demir/vectors_v2.kv'))
    frame,docs,y,splits=reference.prepare(ROOT/'.tools/demir')
    sequences=[[vectors.key_to_index[token] for token in doc if token!='EXTCODEHASH'] for doc in docs]
    sequences=compact_indices(sequences,14638)
    model=keras.models.load_model(root/'last.keras')
    ids=splits['test'];probabilities=[]
    for start in range(0,len(ids),16):
        selected=ids[start:start+16]
        x=keras.utils.pad_sequences([sequences[i] for i in selected],padding='post')
        probabilities.extend(model.predict_on_batch(x).tolist())
    p=np.array(probabilities)
    accuracy=float(np.mean(p.argmax(axis=1)==y[ids]))
    if abs(accuracy-result['evaluation']['accuracy'])>1e-5:
        raise ValueError('Reported reference accuracy does not cover all test examples')
    import hashlib
    prediction=pd.DataFrame({'row_position':ids,'opcode_sha256':[hashlib.sha256(' '.join(docs[i]).encode()).hexdigest() for i in ids],
                             'label':y[ids],'p_clean':p[:,0],'p_reentrancy':p[:,1]})
    prediction.to_csv(root/'test_predictions.csv',index=False,lineterminator='\n')
    save_json(root/'verification.json',{'verified':True,'n_test':len(ids),'accuracy_from_predictions':accuracy,
        'keras_checkpoint_sha256':fingerprint(root/'last.keras'),'predictions_sha256':fingerprint(root/'test_predictions.csv'),
        'scope':'Saved model prediction on all 50 author-notebook test rows; not independent ground truth'})
    print(f'Full reference test verified: n={len(ids)}, accuracy={accuracy:.4f}',flush=True)


if __name__=='__main__':main()
