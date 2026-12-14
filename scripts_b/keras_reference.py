"""TensorFlow checks and batching for a mask-equivalent replay of the reference model."""
import numpy as np


def check_mask_invariance(keras):
    import tensorflow as tf
    model=keras.Sequential([
        keras.layers.Input((None,),dtype='int32'),
        keras.layers.Embedding(5,3,mask_zero=True,trainable=False),
        keras.layers.Bidirectional(keras.layers.LSTM(2)),
        keras.layers.Dense(1),
    ])
    gradients=[]; outputs=[]
    for values in ([[1,2,3]],[[0,1,0,2,3,0]]):
        with tf.GradientTape() as tape:
            output=model(np.array(values,dtype=np.int32),training=False)
            loss=tf.reduce_sum(output)
        outputs.append(output.numpy())
        gradients.append([g.numpy() for g in tape.gradient(loss,model.trainable_variables)])
    output_error=float(np.max(np.abs(outputs[0]-outputs[1])))
    gradient_error=max(float(np.max(np.abs(a-b))) for a,b in zip(*gradients))
    return {'forward_max_error':output_error,'gradient_max_error':gradient_error,
            'passed':output_error<1e-5 and gradient_error<1e-5}


def compact_indices(indices,max_len):
    # pad_sequences uses pre-truncation by default; index zero is masked PUSH.
    result=[]
    for sequence in indices:
        retained=[value for value in sequence[-max_len:] if value!=0]
        result.append(retained or [0])
    return result


def train_compact(keras,model,indices,y,selected,epochs,seed,checkpoint_folder):
    rng=np.random.default_rng(seed)
    history={'loss':[],'accuracy':[],'val_loss':[],'val_accuracy':[]}
    def batch(ids):
        sequences=[indices[int(i)] for i in ids]
        return keras.utils.pad_sequences(sequences,padding='post'),y[ids]
    def evaluate(ids):
        totals={'loss':0.,'accuracy':0.}
        for start in range(0,len(ids),16):
            x,target=batch(ids[start:start+16])
            model.reset_metrics()
            logs=model.test_on_batch(x,target,return_dict=True)
            for key in totals:totals[key]+=float(logs[key])*len(target)
        return {key:value/len(ids) for key,value in totals.items()}
    for epoch in range(epochs):
        order=rng.permutation(selected['train'])
        totals={'loss':0.,'accuracy':0.}
        for start in range(0,len(order),16):
            x,target=batch(order[start:start+16])
            model.reset_metrics()
            logs=model.train_on_batch(x,target,return_dict=True)
            for key in totals:totals[key]+=float(logs[key])*len(target)
        train_logs={key:value/len(order) for key,value in totals.items()}
        val_logs=evaluate(selected['val'])
        for key in ('loss','accuracy'):
            history[key].append(train_logs[key]);history['val_'+key].append(val_logs[key])
        print(f'Reference epoch {epoch+1}/{epochs}: train={train_logs}, val={val_logs}',flush=True)
        checkpoint_folder.mkdir(parents=True,exist_ok=True)
        model.save(checkpoint_folder/'last.keras')
        import json
        (checkpoint_folder/'progress.json').write_text(json.dumps({'epochs_completed':epoch+1,'epochs_planned':epochs,'history':history,'metric_scope':'sample-weighted epoch means'},indent=2),encoding='utf-8')
    return history,evaluate(selected['test'])
