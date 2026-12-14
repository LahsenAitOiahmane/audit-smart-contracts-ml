"""Inference commune, indépendante de Streamlit."""
import re
import time
import numpy as np
import torch
from scripts_b.model import BiLSTMClassifier, encode_tokens


def parse_input(text, input_format='opcodes'):
    if input_format == 'bytecode':
        import pyevmasm
        value = re.sub(r'\s+', '', text)
        if value.startswith('0x'):
            value = value[2:]
        if not value or len(value) % 2 or not re.fullmatch(r'[0-9a-fA-F]+', value):
            raise ValueError('Bytecode hexadécimal invalide (longueur paire requise).')
        tokens = [ins.name for ins in pyevmasm.disassemble_all(bytes.fromhex(value))]
    elif input_format == 'opcodes':
        tokens, skip = [], False
        for word in text.split():
            word = word.upper()
            if skip and re.fullmatch(r'(?:0X)?[0-9A-F]+', word):
                skip = False
                continue
            skip = False
            if not re.fullmatch(r'[A-Z][A-Z0-9_]*', word):
                raise ValueError(f'Opcode invalide : {word}. Utiliser les mnémoniques EVM.')
            tokens.append(word)
            skip = bool(re.fullmatch(r'PUSH(?:[1-9]|[12][0-9]|3[0-2])', word))
    else:
        raise ValueError('Format inconnu.')
    if not tokens:
        raise ValueError('La séquence est vide.')
    return tokens


def load_checkpoint(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    cfg = ckpt['config']
    cls = BiLSTMClassifier
    if cfg.get('implementation') == 'equal_length_dense':
        from scripts_b.efficient_training import HomogeneousBiLSTM
        cls = HomogeneousBiLSTM
    model = cls(vocab_size=len(ckpt['vocab']), **{
        k: cfg[k] for k in ('emb_dim', 'hidden_size', 'num_layers', 'num_classes', 'dropout')})
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return ckpt, model


def predict_single(ckpt, model, tokens):
    if not tokens:
        raise ValueError('La séquence est vide.')
    ids = encode_tokens(tokens, ckpt['vocab'], ckpt['config']['max_len'])
    start = time.perf_counter()
    with torch.inference_mode():
        probs = torch.sigmoid(model(torch.tensor([ids]), torch.tensor([len(ids)])))
    return {
        'scores': {n: float(p) for n, p in zip(ckpt['config']['names'], probs.numpy().reshape(-1))},
        'thresholds': dict(ckpt['thresholds']), 'inference_s': time.perf_counter() - start,
        'input_tokens': len(tokens), 'used_tokens': len(ids),
        'unknown_tokens': sum(t not in ckpt['vocab'] for t in tokens),
    }


def predict_hybrid(bundle, binary_result, static_values):
    cols = bundle['static_cols_hors_reentrance']
    row = np.array([[static_values[c] for c in cols]], dtype=np.float32)
    if not np.isfinite(row).all() or (row < 0).any():
        raise ValueError('Les valeurs statiques doivent être finies et positives ou nulles.')
    z = bundle['static_scaler_hors_reentrance'].transform(row)
    x = np.hstack([[binary_result['scores']['reentrance']], z[0]])
    p = float(bundle['model_hors_reentrance'].predict_proba(x.reshape(1, -1))[0, 1])
    threshold = float(bundle['threshold_hors_reentrance'])
    return {'score': p, 'threshold': threshold, 'signal': p >= threshold}
