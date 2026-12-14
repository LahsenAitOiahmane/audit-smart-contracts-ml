"""Evaluate frozen creation-bytecode XGBoost on manually verified RSD scenarios."""
import hashlib
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from scripts_b.clones import CloneIndex, shingles, strip_metadata
from scripts_b.opcodes import opcode_names
from scripts_b.protocols import binary_metrics, fingerprint, save_json

OUT = ROOT / 'experiments/foscari_rsd_v1'


def collect_candidates(root):
    rows, excluded, documents = [], [], {}
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        if '_ree' in folder.name:
            label = 1
        elif '_safe' in folder.name:
            label = 0
        else:
            excluded.append({'scenario': folder.name, 'reason': 'unknown_label'})
            continue
        files = sorted(folder.glob('*.hex'))
        target = folder / 'C.hex' if (folder / 'C.hex').exists() else files[0] if len(files) == 1 else None
        if target is None:
            excluded.append({'scenario': folder.name, 'reason': 'ambiguous_target_contract'})
            continue
        original = target.read_bytes()
        value = ''.join(original.decode('utf-8').split()).removeprefix('0x')
        if not value or len(value) % 2:
            excluded.append({'scenario': folder.name, 'reason': 'invalid_hex'})
            continue
        raw, removed = strip_metadata(bytes.fromhex(value))
        tokens = opcode_names(raw)
        if not tokens:
            excluded.append({'scenario': folder.name, 'reason': 'empty_opcode_sequence'})
            continue
        text = ' '.join(tokens)
        documents[folder.name] = text
        rows.append({'scenario': folder.name, 'label_reentrance': label,
                     'family': folder.name.split('_', 1)[0],
                     'hex_file': target.name,
                     'source_sha256': hashlib.sha256(original).hexdigest(),
                     'opcode_sha256': hashlib.sha256(text.encode()).hexdigest(),
                     'n_opcodes': len(tokens), 'metadata_removed': removed})
    return pd.DataFrame(rows), pd.DataFrame(excluded, columns=['scenario', 'reason']), documents


def profile(ids, documents):
    sequences = [documents[cid].split() for cid in ids]
    lengths = np.array([len(tokens) for tokens in sequences])
    return {'n': len(sequences), 'median_opcodes': float(np.median(lengths)),
            'fraction_longer_than_256': float(np.mean(lengths > 256)),
            'fraction_with_push0': float(np.mean(['PUSH0' in tokens for tokens in sequences])),
            'fraction_call_in_first_256': float(np.mean(['CALL' in tokens[:256] for tokens in sequences]))}


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    source = ROOT / '.tools/foscari'
    if not source.exists():
        raise FileNotFoundError('Clone the pinned Foscari repository into .tools/foscari first')
    import subprocess
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != protocol['source_revision']:
        raise ValueError('Foscari revision differs from frozen protocol')
    frame, excluded, docs = collect_candidates(source / protocol['cohort'])
    if len(frame) + len(excluded) != 154:
        raise ValueError('Unexpected RSD folder count; inspect source before scoring')
    conflicts = frame.groupby('opcode_sha256').label_reentrance.nunique()
    ambiguous = set(conflicts[conflicts > 1].index)
    for scenario in frame.loc[frame.opcode_sha256.isin(ambiguous), 'scenario']:
        excluded.loc[len(excluded)] = [scenario, 'conflicting_identical_opcodes']
    frame = frame[~frame.opcode_sha256.isin(ambiguous)].copy()
    duplicate = frame.duplicated('opcode_sha256')
    for scenario in frame.loc[duplicate, 'scenario']:
        excluded.loc[len(excluded)] = [scenario, 'duplicate_identical_opcodes']
    frame = frame[~duplicate].copy()
    internal = CloneIndex.load(ROOT / '.tools/validation_v4/clone_index.npz')
    keep = []
    for row in frame.itertuples():
        matches, _, _ = internal.matches(shingles(docs[row.scenario].split()))
        if matches:
            excluded.loc[len(excluded)] = [row.scenario, 'verified_slither_corpus_clone']
        keep.append(not matches)
    frame = frame.loc[keep].sort_values('scenario').reset_index(drop=True)
    if frame.empty or frame.label_reentrance.nunique() != 2:
        raise ValueError('No evaluable two-class cohort remains')

    bundle = joblib.load(ROOT / 'experiments/validation_v4/external/xgboost.joblib')
    probabilities = bundle['model'].predict_proba(
        bundle['vectorizer'].transform([docs[cid] for cid in frame.scenario]))[:, 1]
    with gzip.open(ROOT / '.tools/validation_v4/corpus.json.gz', 'rt', encoding='utf-8') as stream:
        internal_docs = json.load(stream)
    train = pd.read_csv(ROOT / 'experiments/validation_v4/splits/train.csv', dtype={'id': str})
    threshold = float(bundle['threshold'])
    y = frame.label_reentrance.to_numpy()
    decision = probabilities >= threshold
    metrics = binary_metrics(y, probabilities, threshold)
    tn, fp, fn, tp = confusion_matrix(y, decision, labels=[0, 1]).ravel()
    metrics.update({'true_negative': int(tn), 'false_positive': int(fp),
                    'false_negative': int(fn), 'true_positive': int(tp),
                    'balanced_accuracy': float(balanced_accuracy_score(y, decision))})
    families = {name: np.flatnonzero(frame.family.to_numpy() == name)
                for name in sorted(frame.family.unique())}
    family_indices = list(families.values())
    rng = np.random.default_rng(42)
    reps = []
    for _ in range(1000):
        sample = np.concatenate([family_indices[i] for i in
                                 rng.integers(0, len(family_indices), len(family_indices))])
        reps.append(f1_score(y[sample], decision[sample], zero_division=0))
    metrics['family_bootstrap_f1_95'] = np.quantile(reps, [.025, .975]).tolist()
    by_family = []
    for name, indices in families.items():
        by_family.append({'family': name, 'n': len(indices), 'positives': int(y[indices].sum()),
                          'true_positive': int(np.sum(y[indices] & decision[indices])),
                          'false_positive': int(np.sum((1-y[indices]) & decision[indices])),
                          'false_negative': int(np.sum(y[indices] & ~decision[indices]))})
    frame['p_reentrance'] = probabilities
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n')
    excluded.sort_values('scenario').to_csv(OUT / 'exclusions.csv', index=False, lineterminator='\n')
    result = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'model_sha256': fingerprint(ROOT / 'experiments/validation_v4/external/xgboost.joblib'),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'exclusions_sha256': fingerprint(OUT / 'exclusions.csv'),
              'source_revision': revision, 'total_scenarios': 154,
              'retained': len(frame), 'excluded': len(excluded),
              'exclusion_counts': excluded.reason.value_counts().to_dict(),
              'train_input_profile': profile(train.id, internal_docs),
              'benchmark_input_profile': profile(frame.scenario, docs),
              'metrics': metrics, 'by_family': by_family,
              'limitations': [
                  'Creation-bytecode model is evaluated; RSD bins are creation bytecode.',
                  'Ambiguous multi-contract scenarios are excluded before scoring.',
                  'RSD is an authored scenario set, not the prevalence of deployed contracts.',
                  'Prior browsing identified this benchmark source; no claim of historical blindness.',
              ]}
    save_json(OUT / 'results.json', result)
    print(json.dumps({k: result[k] for k in
                      ['total_scenarios', 'retained', 'excluded', 'exclusion_counts', 'metrics']}, indent=2))


if __name__ == '__main__':
    main()
