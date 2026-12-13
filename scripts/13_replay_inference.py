"""Rejoue les checkpoints livrés sur les opcodes restaurés, sans entraîner ni régler de seuil."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from scripts_b.inference import load_checkpoint
from scripts_b.model import encode_tokens

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(4)
    split = pd.read_csv(ROOT / 'data/splits/test.csv')
    docs = [(ROOT / p).read_text(encoding='utf-8').split() for p in split.opcodes_path]
    result = {}
    for task, filename in [('reentrance', 'bilstm_test.csv'), ('multilabel', 'bilstm_multilabel_test.csv')]:
        ckpt, model = load_checkpoint(ROOT / f'models/bilstm_{task}.pt')
        encoded = [torch.tensor(encode_tokens(d, ckpt['vocab'], ckpt['config']['max_len'])) for d in docs]
        probs = []
        with torch.inference_mode():
            for i in range(0, len(encoded), 64):
                batch = encoded[i:i + 64]
                p = torch.sigmoid(model(pad_sequence(batch, batch_first=True), torch.tensor([len(x) for x in batch])))
                probs.append(p.numpy().reshape(len(batch), -1))
        actual = np.concatenate(probs)
        if task == 'reentrance':
            binary_prob = actual[:, 0]
        expected = pd.read_csv(ROOT / 'predictions' / filename)
        cols = [f'p_{n}' for n in ckpt['config']['names']]
        delta = float(np.max(np.abs(actual - expected[cols].to_numpy())))
        assert delta < 1e-4, f'Prédictions incompatibles : {task}, écart {delta}'
        result[task] = {'n': len(split), 'max_absolute_difference': delta}
    import joblib
    bundle = joblib.load(ROOT / 'models/hybrid_fusion.joblib')
    static = pd.read_csv(ROOT / 'static/static_features.csv').set_index('id').loc[split.id]
    cols = bundle['static_cols_hors_reentrance']
    z = bundle['static_scaler_hors_reentrance'].transform(static[cols].to_numpy(np.float32))
    p = bundle['model_hors_reentrance'].predict_proba(np.column_stack([binary_prob, z]))[:, 1]
    expected = pd.read_csv(ROOT / 'predictions/hybrid_test.csv').p_reentrance.to_numpy()
    delta = float(np.max(np.abs(p - expected)))
    # Utiliser les scores binaires non arrondis : près d'une coupure d'arbre,
    # un arrondi du CSV intermédiaire peut changer la branche suivie.
    result['hybrid'] = {'n': len(split), 'max_absolute_difference': delta,
                        'rows_different_over_1e-4': int((np.abs(p - expected) > 1e-4).sum())}
    assert delta < 1e-4, f'Fusion incompatible : écart {delta}'
    (ROOT / 'docs/replay_results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
