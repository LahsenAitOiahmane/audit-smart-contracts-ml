"""Protocoles communs aux nouvelles expériences (aucune dépendance aux CSV de test historiques)."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SAFE_STATIC = ['n_arithm', 'n_unchecked', 'n_access_control']


def validation_roles(frame, seed=42):
    select, rest = train_test_split(frame, train_size=1/3, random_state=seed, stratify=frame.label_reentrance)
    meta, calibration = train_test_split(rest, test_size=.5, random_state=seed, stratify=rest.label_reentrance)
    return {n: d.sort_values('id').reset_index(drop=True) for n, d in
            [('base_selection', select), ('meta_fit', meta), ('calibration', calibration)]}


def threshold_on_calibration(y, probabilities):
    values = np.linspace(.05, .95, 91)
    scores = [f1_score(y, probabilities >= v, zero_division=0) for v in values]
    return float(values[int(np.argmax(scores))])


def binary_metrics(y, p, threshold):
    pred = np.asarray(p) >= threshold
    return {'threshold': threshold, 'n': len(y), 'positives': int(np.sum(y)),
            'accuracy': float(accuracy_score(y, pred)), 'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)), 'f1': float(f1_score(y, pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
            'average_precision': float(average_precision_score(y, p)) if np.any(y) else None}


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8', newline='\n')


def fingerprint(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def paired_f1_gain(y, baseline_decisions, hybrid_decisions, seed=42, replications=1000):
    y=np.asarray(y); baseline_decisions=np.asarray(baseline_decisions); hybrid_decisions=np.asarray(hybrid_decisions)
    rng=np.random.default_rng(seed); deltas=[]
    for _ in range(replications):
        indices=rng.integers(0,len(y),len(y))
        deltas.append(f1_score(y[indices],hybrid_decisions[indices],zero_division=0)-f1_score(y[indices],baseline_decisions[indices],zero_division=0))
    return {'delta_f1':float(f1_score(y,hybrid_decisions,zero_division=0)-f1_score(y,baseline_decisions,zero_division=0)),
            'bootstrap_95':np.quantile(deltas,[.025,.975]).tolist(),'replications':replications,'seed':seed,
            'scope':'Bootstrap apparié par contrat ; ne corrige ni clones proches ni sélection antérieure sur test.'}
