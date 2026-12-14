"""Build clone components and group-disjoint roles before model fitting."""
import gzip
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from scripts_b.csv_io import read_contract_csv
from sklearn.model_selection import StratifiedGroupKFold
from scripts_b.clones import CloneIndex, strip_metadata, shingles
from scripts_b.opcodes import opcode_names
from scripts_b.protocols import save_json, fingerprint


def main():
    out = ROOT / 'experiments/validation_v4'
    cache = ROOT / '.tools/validation_v4'
    cache.mkdir(parents=True, exist_ok=True)
    (out / 'splits').mkdir(parents=True, exist_ok=True)
    protocol = json.loads((out / 'protocol.json').read_text())
    dataset = read_contract_csv(ROOT / 'data/processed/dataset_v2.csv').sort_values('id').reset_index(drop=True)
    expected = set(dataset.id)
    docs = {}
    stripped = 0
    for number in (0, 8):
        frame = pd.read_parquet(ROOT / f'.tools/slither_contracts{number}.parquet', columns=['bytecode'])
        for value in frame.bytecode:
            value = (value or '').strip().lower().removeprefix('0x')
            cid = hashlib.sha256(value.encode()).hexdigest()
            if cid not in expected or cid in docs:
                continue
            raw, removed = strip_metadata(bytes.fromhex(value))
            tokens = opcode_names(raw)
            if not tokens:
                raise ValueError(f'Empty cleaned code: {cid}')
            stripped += removed
            docs[cid] = ' '.join(tokens)
    if set(docs) != expected:
        raise ValueError('Incomplete corpus')
    with gzip.open(cache / 'corpus.json.gz', 'wt', encoding='utf-8', compresslevel=1) as handle:
        json.dump(docs, handle)
    parent = {cid: cid for cid in expected}
    def find(cid):
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid
    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)
    index = CloneIndex()
    edges = []
    for i, cid in enumerate(dataset.id):
        values = shingles(docs[cid].split())
        matches, m, exact_hash = index.matches(values)
        for other, score in matches:
            union(cid, other)
            edges.append({'a': other, 'b': cid, 'jaccard': score})
        index.insert(cid, values, m, exact_hash)
        if (i + 1) % 1000 == 0:
            print(f'{i+1}/{len(dataset)} contracts; {len(edges)} verified edges', flush=True)
    dataset['group'] = [find(cid) for cid in dataset.id]
    dataset['fold'] = -1
    cv = StratifiedGroupKFold(n_splits=30, shuffle=True, random_state=protocol['split_seed'])
    for fold, (_, indices) in enumerate(cv.split(dataset, dataset.label_reentrance, dataset.group)):
        dataset.loc[indices, 'fold'] = fold
    fold_to_role = {f: role for role, folds in protocol['fold_roles'].items() for f in folds}
    dataset['role'] = dataset.fold.map(fold_to_role)
    assert dataset.groupby('group').role.nunique().max() == 1
    dataset[['id', 'group', 'fold', 'role']].to_csv(out / 'groups.csv', index=False, lineterminator='\n')
    pd.DataFrame(edges, columns=['a', 'b', 'jaccard']).to_csv(out / 'edges.csv', index=False, lineterminator='\n')
    counts = {}
    for role, frame in dataset.groupby('role'):
        if frame.label_reentrance.nunique() != 2:
            raise ValueError(f'Role {role} has only one label; protocol not feasible')
        frame.to_csv(out / 'splits' / f'{role}.csv', index=False, lineterminator='\n')
        counts[role] = {'n': len(frame), 'positives': int(frame.label_reentrance.sum()), 'groups': frame.group.nunique()}
    index.save(cache / 'clone_index.npz')
    old = pd.concat([read_contract_csv(ROOT / f'data/splits/{n}.csv')[['id']].assign(old_role=n) for n in ['train', 'val', 'test']])
    old = dataset[['id','group']].merge(old, on='id', validate='one_to_one')
    mixed = int((old.groupby('group').old_role.nunique() > 1).sum())
    save_json(out / 'groups_summary.json', {
        'metadata_removed': stripped, 'n_contracts': len(dataset), 'n_groups': dataset.group.nunique(),
        'largest_group': int(dataset.groupby('group').size().max()), 'verified_edges': len(edges),
        'historical_cross_split_groups': mixed, 'role_counts': counts, 'protocol_sha256': fingerprint(out / 'protocol.json'),
        'limitations': ['LSH candidate retrieval is approximate and can miss clones.',
                        'Verified similarity concerns hashed opcode 8-gram sets, not semantic equivalence.',
                        'Connected components are conservative: endpoints need not have similarity >= .9.',
                        'This grouped resplit uses a corpus examined previously; it is not a blind test.']})
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == '__main__':
    main()
