"""Reproducible CGT runtime benchmark with one source held out from model development."""
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from scripts_b.clones import CloneIndex, shingles, strip_metadata
from scripts_b.csv_io import read_contract_csv
from scripts_b.opcodes import opcode_names
from scripts_b.protocols import binary_metrics, fingerprint, save_json, threshold_on_calibration

OUT = ROOT / 'experiments/runtime_source_v1'


def fetch_runtime(item):
    revision, cid = item
    cache = ROOT / '.tools/cgt/runtime' / f'{cid}.rt.hex'
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        url = f'https://raw.githubusercontent.com/gsalzer/cgt/{revision}/runtime/{cid}.rt.hex'
        for attempt in range(4):
            try:
                response = requests.get(url, timeout=(15, 60))
                response.raise_for_status()
                cache.write_bytes(response.content)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
    value = ''.join(cache.read_text(encoding='utf-8').split()).removeprefix('0x')
    raw, removed = strip_metadata(bytes.fromhex(value))
    return cid, opcode_names(raw), removed


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    revision = protocol['cgt_revision']
    raw = ROOT / '.tools/cgt' / f'consolidated_{revision}.csv'
    if not raw.exists():
        response = requests.get(f'https://raw.githubusercontent.com/gsalzer/cgt/{revision}/consolidated.csv', timeout=90)
        response.raise_for_status()
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(response.content)
    frame = read_contract_csv(raw, sep=';')
    frame = frame[(frame.swc == 107) & frame.fp_runtime.notna() &
                  frame.property_holds.isin(['t', 'f'])].copy()
    conflict = frame.groupby('fp_runtime').property_holds.nunique()
    ambiguous = set(conflict[conflict > 1].index)
    frame = frame[~frame.fp_runtime.isin(ambiguous)]
    # If a runtime occurs in eThor and another source, it belongs to test only.
    held = protocol['held_out_source']
    test_hashes = set(frame.loc[frame.dataset == held, 'fp_runtime'])
    frame['role'] = np.where(frame.fp_runtime.isin(test_hashes), 'test', 'development')
    frame['held_source_row'] = frame.dataset.eq(held)
    frame = frame.sort_values(['fp_runtime', 'held_source_row', 'dataset'],
                              ascending=[True, False, True])
    frame = frame.drop_duplicates('fp_runtime').sort_values('fp_runtime').reset_index(drop=True)
    frame = frame.drop(columns='held_source_row')
    keys = frame.fp_runtime.tolist()
    print(f'Downloading/reading {len(keys)} unique runtime contracts', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        payloads = list(pool.map(fetch_runtime, [(revision, cid) for cid in keys]))
    docs = {cid: tokens for cid, tokens, _ in payloads}
    removed = {cid: value for cid, _, value in payloads}
    frame = frame[frame.fp_runtime.map(lambda cid: len(docs[cid]) > 0)].copy()
    frame['metadata_removed'] = frame.fp_runtime.map(removed)
    frame['label_reentrance'] = (frame.property_holds == 't').astype(int)
    frame['n_opcodes'] = frame.fp_runtime.map(lambda cid: len(docs[cid]))
    frame['opcode_sha256'] = frame.fp_runtime.map(
        lambda cid: hashlib.sha256(' '.join(docs[cid]).encode()).hexdigest())
    # Identical normalized opcode sequences with contradictory labels are unusable.
    clash = frame.groupby('opcode_sha256').label_reentrance.nunique()
    bad = set(clash[clash > 1].index)
    frame = frame[~frame.opcode_sha256.isin(bad)].copy()
    frame = frame.sort_values(['role', 'fp_runtime'], ascending=[False, True])
    frame = frame.drop_duplicates('opcode_sha256').reset_index(drop=True)
    index = CloneIndex()
    test_parent = {cid: cid for cid in frame.loc[frame.role == 'test', 'fp_runtime']}
    def find_test(cid):
        while test_parent[cid] != cid:
            test_parent[cid] = test_parent[test_parent[cid]]
            cid = test_parent[cid]
        return cid
    for row in frame.loc[frame.role == 'test'].itertuples():
        cid = row.fp_runtime
        values = shingles(docs[cid])
        matches, signature, hashes = index.matches(values)
        for other, _ in matches:
            a, b = find_test(cid), find_test(other)
            test_parent[max(a, b)] = min(a, b)
        index.insert(cid, values, signature, hashes)
    keep = []
    near_matches = 0
    for row in frame.itertuples():
        if row.role == 'test':
            keep.append(True)
        else:
            found, _, _ = index.matches(shingles(docs[row.fp_runtime]))
            near_matches += bool(found)
            keep.append(not found)
    frame = frame.loc[keep].copy().reset_index(drop=True)
    dev = frame[frame.role == 'development'].copy()
    parent = {cid: cid for cid in dev.fp_runtime}
    def find(cid):
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid
    dev_index = CloneIndex()
    for cid in dev.fp_runtime:
        values = shingles(docs[cid])
        matches, signature, hashes = dev_index.matches(values)
        for other, _ in matches:
            a, b = find(cid), find(other)
            parent[max(a, b)] = min(a, b)
        dev_index.insert(cid, values, signature, hashes)
    dev['group'] = [find(cid) for cid in dev.fp_runtime]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_rows, cal_rows = next(folds.split(dev, dev.label_reentrance, dev.group))
    train_ids = dev.iloc[train_rows].fp_runtime.to_numpy()
    cal_ids = dev.iloc[cal_rows].fp_runtime.to_numpy()
    frame.loc[frame.fp_runtime.isin(train_ids), 'role'] = 'train'
    frame.loc[frame.fp_runtime.isin(cal_ids), 'role'] = 'calibration'
    groups = dict(zip(dev.fp_runtime, dev.group))
    groups.update({cid: find_test(cid) for cid in test_parent})
    frame['group'] = frame.fp_runtime.map(groups)
    frame = frame.sort_values('fp_runtime').reset_index(drop=True)
    assert set(frame.role) == {'train', 'calibration', 'test'}
    assert frame.groupby('opcode_sha256').role.nunique().max() == 1
    assert frame.groupby('group').role.nunique().max() == 1
    frame.to_csv(OUT / 'cohort.csv', index=False, lineterminator='\n')
    train = frame[frame.role == 'train']
    cal = frame[frame.role == 'calibration']
    test = frame[frame.role == 'test']
    model = make_pipeline(
        TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                        ngram_range=(1, 2), max_features=6000, min_df=2,
                        sublinear_tf=True, dtype=np.float32),
        LogisticRegression(C=1, class_weight='balanced', max_iter=1000, random_state=42),
    )
    model.fit([' '.join(docs[cid]) for cid in train.fp_runtime], train.label_reentrance)
    pc = model.predict_proba([' '.join(docs[cid]) for cid in cal.fp_runtime])[:, 1]
    threshold = threshold_on_calibration(cal.label_reentrance, pc)
    pt = model.predict_proba([' '.join(docs[cid]) for cid in test.fp_runtime])[:, 1]
    test_groups = test.group.to_numpy()
    clusters = [np.flatnonzero(test_groups == group) for group in np.unique(test_groups)]
    rng = np.random.default_rng(42)
    from sklearn.metrics import f1_score
    scores = []
    labels = test.label_reentrance.to_numpy()
    for _ in range(1000):
        sample = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
        scores.append(f1_score(labels[sample], pt[sample] >= threshold, zero_division=0))
    predictions = test[['fp_runtime', 'dataset', 'label_reentrance', 'n_opcodes']].copy()
    predictions['p_reentrance'] = pt
    predictions.to_csv(OUT / 'test_predictions.csv', index=False, lineterminator='\n')
    joblib.dump({'model': model, 'threshold': threshold, 'input': 'runtime_opcode_names'}, OUT / 'model.joblib')
    result = {
        'protocol_sha256': fingerprint(OUT / 'protocol.json'),
        'cohort_sha256': fingerprint(OUT / 'cohort.csv'),
        'test_predictions_sha256': fingerprint(OUT / 'test_predictions.csv'),
        'source_revision': revision,
        'conflicting_runtime_hashes_removed': len(ambiguous),
        'conflicting_normalized_opcode_sequences_removed': len(bad),
        'near_test_clones_removed_from_development': near_matches,
        'roles': {role: {'n': int((frame.role == role).sum()),
                         'positives': int(frame.loc[frame.role == role, 'label_reentrance'].sum())}
                  for role in ['train', 'calibration', 'test']},
        'threshold_from_calibration': threshold,
        'calibration': binary_metrics(cal.label_reentrance, pc, threshold),
        'held_out_test': {**binary_metrics(test.label_reentrance, pt, threshold),
                          'clone_group_bootstrap_f1_95': np.quantile(scores, [.025, .975]).tolist(),
                          'groups': len(clusters)},
        'limitations': [
            'eThor was named as a source in prior exploratory CGT work; this is source-held-out, not historically blind.',
            'Different CGT contributing datasets may still operationalize SWC-107 differently.',
            'Source-specific class balance limits transport to arbitrary on-chain contracts.',
            'Opcode n-grams cannot prove a reentrant execution path.',
        ],
    }
    save_json(OUT / 'results.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
