"""Inference with the held-out-source CGT runtime model."""
import re
from pathlib import Path

import joblib

from scripts_b.clones import strip_metadata
from scripts_b.opcodes import opcode_names


def predict_runtime_hex(value, bundle_path):
    compact = re.sub(r'\s+', '', value).removeprefix('0x')
    if not compact or len(compact) % 2 or re.fullmatch(r'[0-9a-fA-F]+', compact) is None:
        raise ValueError('Bytecode runtime hexadécimal invalide.')
    raw, removed = strip_metadata(bytes.fromhex(compact))
    tokens = opcode_names(raw)
    if not tokens:
        raise ValueError('Aucun opcode dans le bytecode runtime.')
    bundle = joblib.load(Path(bundle_path))
    score = float(bundle['model'].predict_proba([' '.join(tokens)])[0, 1])
    threshold = float(bundle['threshold'])
    return {'score': score, 'threshold': threshold, 'signal': score >= threshold,
            'n_opcodes': len(tokens), 'metadata_removed': removed,
            'input': 'deployed_runtime_bytecode',
            'validation': 'eThor source-held-out: precision 0.267, recall 0.387, F1 0.316',
            'interpretation': 'Experimental screening signal; requires independent audit.'}
