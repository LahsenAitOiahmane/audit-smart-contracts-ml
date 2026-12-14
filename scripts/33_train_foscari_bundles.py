"""Train on verified aggregated contracts; evaluate once on held-out RSD scenarios."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from scripts_b.clones import CloneIndex, shingles, strip_metadata
from scripts_b.opcodes import opcode_names
from scripts_b.protocols import binary_metrics, fingerprint, save_json, threshold_on_calibration

OUT = ROOT / 'experiments/foscari_train_v1'
SOURCE = ROOT / '.tools/foscari'


def encode_folder(folder):
    opcode_parts, hex_parts = [], []
    files = sorted(folder.glob('*.hex'))
    if not files:
        raise ValueError(f'No compiled bytecode: {folder}')
    for file in files:
        value = ''.join(file.read_text(encoding='utf-8').split()).removeprefix('0x')
        if not value:
            continue
        if len(value) % 2:
            raise ValueError(f'Invalid hex: {file}')
        raw, _ = strip_metadata(bytes.fromhex(value))
        tokens = opcode_names(raw)
        if not tokens:
            raise ValueError(f'Empty bytecode: {file}')
        opcode_parts.append(' '.join(tokens))
        hex_parts.append(raw.hex())
    if not opcode_parts:
        raise ValueError(f'No nonempty compiled bytecode: {folder}')
    return ' '.join(opcode_parts), '|'.join(hex_parts), len(opcode_parts)


def candidates():
    return {
        'opcode_tfidf': make_pipeline(
            TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                            ngram_range=(1, 2), max_features=6000, min_df=2,
                            sublinear_tf=True, dtype=np.float32),
            LogisticRegression(C=1, class_weight='balanced', max_iter=1000, random_state=42)),
        'hex_char_tfidf': make_pipeline(
            TfidfVectorizer(analyzer='char', ngram_range=(4, 6), max_features=12000,
                            min_df=2, sublinear_tf=True, dtype=np.float32),
            LogisticRegression(C=1, class_weight='balanced', max_iter=1000, random_state=42)),
    }


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    import subprocess
    revision = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != protocol['source_revision']:
        raise ValueError('Foscari source revision changed')
    base = SOURCE / 'benchmarks'
    rows, opcode_docs, hex_docs = [], {}, {}
    for label, value in [('reentrant', 1), ('safe', 0)]:
        root = base / 'aggregated-benchmark/bins' / label
        for folder in sorted(p for p in root.iterdir() if p.is_dir() and any(p.glob('*.hex'))):
            cid = 'agg/' + label + '/' + folder.name
            opcodes, hexcode, count = encode_folder(folder)
            opcode_docs[cid], hex_docs[cid] = opcodes, hexcode
            rows.append({'id': cid, 'cohort': 'aggregated', 'label_reentrance': value,
                         'family': folder.name, 'n_artifacts': count,
                         'opcode_sha256': hashlib.sha256(opcodes.encode()).hexdigest(),
                         'hex_sha256': hashlib.sha256(hexcode.encode()).hexdigest()})
    for folder in sorted(p for p in (base / 'RSD/bins').iterdir() if p.is_dir()):
        label = 1 if '_ree' in folder.name else 0 if '_safe' in folder.name else None
        if label is None:
            raise ValueError(f'Unrecognized RSD label: {folder}')
        cid = 'rsd/' + folder.name
        opcodes, hexcode, count = encode_folder(folder)
        opcode_docs[cid], hex_docs[cid] = opcodes, hexcode
        rows.append({'id': cid, 'cohort': 'RSD', 'label_reentrance': label,
                     'family': folder.name.split('_', 1)[0], 'n_artifacts': count,
                     'opcode_sha256': hashlib.sha256(opcodes.encode()).hexdigest(),
                     'hex_sha256': hashlib.sha256(hexcode.encode()).hexdigest()})
    frame = pd.DataFrame(rows)
    if (frame.cohort == 'aggregated').sum() != 410 or (frame.cohort == 'RSD').sum() != 154:
        raise ValueError('Unexpected source inventory')
    train = frame[frame.cohort == 'aggregated'].copy()
    test = frame[frame.cohort == 'RSD'].copy()
    test_conflicts = test.groupby('hex_sha256').label_reentrance.nunique()
    conflicting_test_hashes = set(test_conflicts[test_conflicts > 1].index)
    contradictory = train.groupby('hex_sha256').label_reentrance.nunique()
    bad = set(contradictory[contradictory > 1].index)
    train = train[~train.hex_sha256.isin(bad)].copy()
    exact_duplicates = int(train.duplicated('hex_sha256').sum())
    train = train.drop_duplicates('hex_sha256').copy()
    test_index = CloneIndex()
    for cid in test.id:
        vals = shingles(opcode_docs[cid].split())
        matches, signature, digest = test_index.matches(vals)
        test_index.insert(cid, vals, signature, digest)
    keep, near_removed = [], 0
    for cid in train.id:
        matches, _, _ = test_index.matches(shingles(opcode_docs[cid].split()))
        near_removed += bool(matches)
        keep.append(not matches)
    train = train.loc[keep].copy().reset_index(drop=True)
    parent = {cid: cid for cid in train.id}
    def find(cid):
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid
    index = CloneIndex()
    for cid in train.id:
        vals = shingles(opcode_docs[cid].split())
        matches, signature, digest = index.matches(vals)
        for other, _ in matches:
            a, b = find(cid), find(other)
            parent[max(a, b)] = min(a, b)
        index.insert(cid, vals, signature, digest)
    train['group'] = [find(cid) for cid in train.id]
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
        train, train.label_reentrance, train.group))
    selection_idx = folds[0][1]
    calibration_idx = folds[1][1]
    training_idx = np.setdiff1d(np.arange(len(train)), np.r_[selection_idx, calibration_idx])
    train['role'] = 'train'
    train.loc[selection_idx, 'role'] = 'selection'
    train.loc[calibration_idx, 'role'] = 'calibration'
    test['role'] = 'test'
    test['group'] = test.id
    roles = pd.concat([train, test]).sort_values('id').reset_index(drop=True)
    if roles.groupby('group').role.nunique().max() != 1:
        raise ValueError('Near-clone group crosses development roles')
    roles.to_csv(OUT / 'roles.csv', index=False, lineterminator='\n')

    trained = {}
    selection = {}
    for name, model in candidates().items():
        docs = opcode_docs if name == 'opcode_tfidf' else hex_docs
        model.fit([docs[cid] for cid in train.iloc[training_idx].id],
                  train.iloc[training_idx].label_reentrance)
        p = model.predict_proba([docs[cid] for cid in train.iloc[selection_idx].id])[:, 1]
        selection[name] = binary_metrics(train.iloc[selection_idx].label_reentrance, p, .5)
        trained[name] = model
    selected = max(selection, key=lambda name: selection[name]['f1'])
    model = trained[selected]
    docs = opcode_docs if selected == 'opcode_tfidf' else hex_docs
    pcal = model.predict_proba([docs[cid] for cid in train.iloc[calibration_idx].id])[:, 1]
    threshold = threshold_on_calibration(train.iloc[calibration_idx].label_reentrance, pcal)
    ptest = model.predict_proba([docs[cid] for cid in test.id])[:, 1]
    y = test.label_reentrance.to_numpy()
    metrics = binary_metrics(y, ptest, threshold)
    tn, fp, fn, tp = confusion_matrix(y, ptest >= threshold, labels=[0, 1]).ravel()
    metrics.update({'true_negative': int(tn), 'false_positive': int(fp),
                    'false_negative': int(fn), 'true_positive': int(tp)})
    family = test.family.to_numpy()
    clusters = [np.flatnonzero(family == value) for value in np.unique(family)]
    rng = np.random.default_rng(42)
    bootstrap = []
    for _ in range(1000):
        sample = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
        bootstrap.append(f1_score(y[sample], ptest[sample] >= threshold, zero_division=0))
    metrics['family_bootstrap_f1_95'] = np.quantile(bootstrap, [.025, .975]).tolist()
    metrics['families'] = len(clusters)
    by_family = []
    for value in sorted(np.unique(family)):
        mask = family == value
        by_family.append({'family': value, 'n': int(mask.sum()),
                          'positives': int(y[mask].sum()),
                          'true_positive': int(np.sum(y[mask] & (ptest[mask] >= threshold))),
                          'false_positive': int(np.sum((1-y[mask]) & (ptest[mask] >= threshold))),
                          'false_negative': int(np.sum(y[mask] & (ptest[mask] < threshold)))})
    pred = test[['id', 'family', 'label_reentrance', 'n_artifacts']].copy()
    pred['p_reentrance'] = ptest
    pred.to_csv(OUT / 'test_predictions.csv', index=False, lineterminator='\n')
    joblib.dump({'model': model, 'threshold': threshold, 'representation': selected}, OUT / 'model.joblib')
    results = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
               'roles_sha256': fingerprint(OUT / 'roles.csv'),
               'test_predictions_sha256': fingerprint(OUT / 'test_predictions.csv'),
               'source_revision': revision, 'contradictory_aggregated_hex_groups_removed': len(bad),
               'duplicate_identical_aggregated_hex_bundles_removed': exact_duplicates,
               'contradictory_identical_rsd_hex_bundles': len(conflicting_test_hashes),
               'near_test_clones_removed_from_training_pool': near_removed,
               'roles': {role: {'n': int((roles.role == role).sum()),
                                'positives': int(roles.loc[roles.role == role, 'label_reentrance'].sum())}
                         for role in ['train', 'selection', 'calibration', 'test']},
               'selection': selection, 'selected': selected,
               'threshold_from_calibration': threshold,
               'calibration': binary_metrics(train.iloc[calibration_idx].label_reentrance, pcal, threshold),
               'held_out_rsd': metrics, 'held_out_by_family': by_family,
               'limitations': ['Each labeled source can compile into several contracts; all compiled artifacts form one input.',
                               'This benchmark source was inspected in prior work; RSD was not used to fit or choose the candidate or threshold.',
                               'A high score on authored scenarios would not establish population-wide on-chain reliability.']}
    save_json(OUT / 'results.json', results)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()
