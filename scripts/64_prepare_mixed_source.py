"""Prepare clone-disjoint multi-provenance source-level training roles."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from scripts_b.clones import CloneIndex, shingles
from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import remove_comments

OUT = ROOT / 'experiments/mixed_source_v1'
FOSCARI = ROOT / '.tools/foscari'
CGT = ROOT / '.tools/cgt_upstream'


def tokens(raw):
    return re.findall(r'[A-Za-z_]\w*|\d+|[^\s]',
                      remove_comments(raw.decode('utf-8', 'replace')))


def path_for_external(row):
    if row.dataset == 'fuerst':
        return ROOT / '.tools/fuerst' / row.id
    return FOSCARI / 'benchmarks/RSD/src' / (row.id.removeprefix('rsd/') + '.sol')


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    f_manifest = ROOT / 'experiments/foscari_aggregated_inventory_v1/manifest.csv'
    c_labels = CGT / 'consolidated.csv'
    c_test = ROOT / 'experiments/cgt_real_transfer_v1/clean_manifest.csv'
    external = ROOT / 'experiments/source_transfer_v1/cohort.csv'
    for path, key in ((f_manifest, 'foscari_manifest_sha256'), (c_labels, 'cgt_labels_sha256'),
                      (c_test, 'cgt_test_sha256'), (external, 'other_test_sha256')):
        if fingerprint(path) != protocol[key]:
            raise ValueError(f'Frozen input changed: {path}')
    for root, key in ((FOSCARI, 'foscari_revision'), (CGT, 'cgt_revision')):
        if subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip() != protocol[key]:
            raise ValueError(f'Pinned source revision changed: {root}')
    test_index = CloneIndex()
    tests = []
    for row in pd.read_csv(c_test, dtype={'fp_sol': str}).itertuples(index=False):
        tests.append((f'cgt/{row.fp_sol}', CGT / 'source' / (row.fp_sol + '.sol'), row.source_sha256))
    for row in pd.read_csv(external, dtype={'id': str}).itertuples(index=False):
        tests.append((f'{row.dataset}/{row.id}', path_for_external(row), row.source_sha256))
    for key, path, expected in tests:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f'Evaluation source changed: {key}')
        test_index.insert(key, shingles(tokens(raw)))
    candidates = []
    for row in pd.read_csv(f_manifest, dtype={'contract_id': str}).itertuples(index=False):
        label_dir = 'reentrant' if row.label_reentrance else 'safe'
        path = FOSCARI / 'benchmarks/aggregated-benchmark/src' / label_dir / (row.contract_id + '.sol')
        candidates.append({'id': f'foscari/{label_dir}/{row.contract_id}',
                           'origin': 'foscari', 'label_reentrance': int(row.label_reentrance),
                           'path': path, 'expected_sha256': row.source_sha256})
    labels = pd.read_csv(c_labels, sep=';', dtype=str)
    reentrancy = labels[(labels.swc == '107') & labels.fp_sol.notna()]
    consistent = reentrancy.groupby('fp_sol').property_holds.nunique()
    allowed = set(consistent[consistent == 1].index)
    selected = reentrancy[(reentrancy.fp_sol.isin(allowed)) &
                          (reentrancy.dataset.isin(['CodeSmells', 'Doublade']))]
    selected = selected.sort_values(['dataset', 'fp_sol', 'id']).drop_duplicates('fp_sol')
    for row in selected.itertuples(index=False):
        candidates.append({'id': f'cgt/{row.dataset}/{row.fp_sol}',
                           'origin': f'cgt_{row.dataset}',
                           'label_reentrance': int(row.property_holds == 't'),
                           'path': CGT / 'source' / (row.fp_sol + '.sol'),
                           'expected_sha256': ''})
    candidates.sort(key=lambda item: item['id'])
    records = {}
    values = {}
    for item in candidates:
        path = item['path']
        if not path.exists():
            records[item['id']] = {**item, 'source_sha256': '', 'reason': 'missing_source'}
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if item['expected_sha256'] and digest != item['expected_sha256']:
            raise ValueError(f'Foscari source changed: {item["id"]}')
        reason = '' if extract_functions(raw) else 'no_named_functions'
        records[item['id']] = {**item, 'source_sha256': digest, 'reason': reason}
        if not reason:
            values[item['id']] = shingles(tokens(raw))
    by_hash = {}
    for cid, item in records.items():
        if not item['reason']:
            by_hash.setdefault(item['source_sha256'], []).append(cid)
    for ids in by_hash.values():
        labels_here = {records[cid]['label_reentrance'] for cid in ids}
        if len(labels_here) > 1:
            for cid in ids:
                records[cid]['reason'] = 'conflicting_exact_labels'
        else:
            for cid in ids[1:]:
                records[cid]['reason'] = 'duplicate_source'
    for cid, item in records.items():
        if not item['reason'] and test_index.matches(values[cid])[0]:
            item['reason'] = 'near_evaluation'
    eligible = sorted(cid for cid, item in records.items() if not item['reason'])
    parent = {cid: cid for cid in eligible}

    def find(cid):
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    index = CloneIndex()
    for cid in eligible:
        matches, signature, digest = index.matches(values[cid])
        for other, _ in matches:
            union(cid, other)
        index.insert(cid, values[cid], signature, digest)
    groups = {}
    for cid in eligible:
        groups.setdefault(find(cid), []).append(cid)
    for component, ids in groups.items():
        if len({records[cid]['label_reentrance'] for cid in ids}) > 1:
            for cid in ids:
                records[cid]['reason'] = 'conflicting_near_clone_labels'
        else:
            for cid in ids[1:]:
                records[cid]['reason'] = 'duplicate_near_clone'
    retained = [records[cid] for cid in eligible if not records[cid]['reason']]
    retained.sort(key=lambda item: item['id'])
    frame = pd.DataFrame([{'id': item['id'], 'origin': item['origin'],
                           'label_reentrance': item['label_reentrance'],
                           'source_sha256': item['source_sha256'],
                           'source_path': str(item['path'].relative_to(ROOT)).replace('\\', '/'),
                           'clone_component': find(item['id'])} for item in retained])
    if frame.empty or frame.label_reentrance.nunique() != 2 or frame.label_reentrance.value_counts().min() < 5:
        raise ValueError('Insufficient two-class development cohort')
    strata = frame.origin.astype(str) + ':' + frame.label_reentrance.astype(str)
    if strata.value_counts().min() < 5:
        raise ValueError('Insufficient provenance/label stratum')
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # StratifiedKFold returns (train, test); fold 0 is the calibration holdout.
    training, calibration = next(iter(split.split(frame, strata)))
    frame['role'] = 'train'
    frame.loc[calibration, 'role'] = 'calibration'
    frame.to_csv(OUT / 'roles.csv', index=False, lineterminator='\n')
    audit = pd.DataFrame([{'id': cid, 'origin': item['origin'],
                           'label_reentrance': item['label_reentrance'],
                           'source_sha256': item['source_sha256'],
                           'reason': item['reason'] or 'retained'}
                          for cid, item in sorted(records.items())])
    audit.to_csv(OUT / 'audit.csv', index=False, lineterminator='\n')
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'evaluation_sources_indexed': len(tests), 'candidates': len(candidates),
              'retained': len(frame), 'retained_positives': int(frame.label_reentrance.sum()),
              'audit_counts': audit.reason.value_counts().to_dict(),
              'roles': {role: {'n': len(group), 'positives': int(group.label_reentrance.sum()),
                               'origins': group.origin.value_counts().to_dict()}
                        for role, group in frame.groupby('role')},
              'roles_sha256': fingerprint(OUT / 'roles.csv'),
              'audit_sha256': fingerprint(OUT / 'audit.csv'),
              'limitations': protocol['limitations']}
    save_json(OUT / 'inventory.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
