"""Audit training overlap and near-duplicate sources for the frozen CGT subgroup."""
import hashlib
import importlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.clones import CloneIndex, shingles
from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import remove_comments

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/call_graph_gate_cgt_clone_v1'
PREDICTIONS = ROOT / 'experiments/call_graph_gate_aggregated_v1/predictions.csv'
MANIFEST = ROOT / 'experiments/foscari_aggregated_inventory_v1/manifest.csv'
ROLES = ROOT / 'experiments/scrubd_real_v2/roles.csv'
CD = ROOT / 'experiments/scrubd_functions_v1/cd_cohort.csv'
CD_SOURCES = ROOT / '.tools/scrubd/SCRUBD-CD/data/solidity_codes'
CGT_SOURCES = ROOT / '.tools/foscari/benchmarks/aggregated-benchmark/src'


def tokens(code):
    return re.findall(r'[A-Za-z_]\w*|\d+|[^\s]', remove_comments(code))


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    for path, key in ((PREDICTIONS, 'predictions_sha256'),
                      (MANIFEST, 'manifest_sha256'), (ROLES, 'roles_sha256')):
        if fingerprint(path) != protocol[key]:
            raise ValueError(f'Frozen input changed: {path}')
    cd = pd.read_csv(CD, dtype={'id': str})
    roles = pd.read_csv(ROLES, dtype={'id': str})[['id', 'role']]
    development = cd.merge(roles, on='id', validate='one_to_one')
    development = development[development.role.isin(['train', 'calibration'])]
    train_index = CloneIndex()
    for filename, group in development.groupby('source_file'):
        source = (CD_SOURCES / filename).read_bytes()
        if hashlib.sha256(source).hexdigest() != group.source_sha256.iloc[0]:
            raise ValueError(f'Training source changed: {filename}')
        functions = {(fn.contract, fn.name, fn.start_line): fn for fn in extract_functions(source)}
        for _, row in group.iterrows():
            fn = functions[(row.contract, row['function'], int(row.start_line))]
            if hashlib.sha256(fn.code.encode()).hexdigest() != row.function_sha256:
                raise ValueError(f'Training function changed: {row.id}')
            train_index.insert(row.id, shingles(tokens(fn.code)))
    predictions = pd.read_csv(PREDICTIONS, dtype={'contract_id': str})
    predictions = predictions[predictions.origin == '_cgt'].sort_values('contract_id')
    manifest = pd.read_csv(MANIFEST, dtype={'contract_id': str}).set_index('contract_id')
    if len(predictions) != 88 or int(predictions.label_reentrance.sum()) != 66:
        raise ValueError('Unexpected CGT subgroup')
    parent = {cid: cid for cid in predictions.contract_id}

    def find(cid):
        while parent[cid] != cid:
            parent[cid] = parent[parent[cid]]
            cid = parent[cid]
        return cid

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    source_index = CloneIndex()
    rows = []
    for row in predictions.itertuples(index=False):
        metadata = manifest.loc[row.contract_id]
        source_path = CGT_SOURCES / ('reentrant' if row.label_reentrance else 'safe') / (row.contract_id + '.sol')
        source = source_path.read_bytes()
        if hashlib.sha256(source).hexdigest() != metadata.source_sha256:
            raise ValueError(f'Evaluation source changed: {row.contract_id}')
        code = source.decode('utf-8', 'replace')
        matches, signature, digest = source_index.matches(shingles(tokens(code)))
        for match, _ in matches:
            union(row.contract_id, match)
        source_index.insert(row.contract_id, shingles(tokens(code)), signature, digest)
        training_matches = set()
        for fn in extract_functions(source):
            candidates, _, _ = train_index.matches(shingles(tokens(fn.code)))
            training_matches.update(key for key, _ in candidates)
        rows.append({'contract_id': row.contract_id,
                     'label_reentrance': int(row.label_reentrance),
                     'near_training': int(bool(training_matches)),
                     'training_match_count': len(training_matches)})
    audit = pd.DataFrame(rows)
    audit['clone_component'] = audit.contract_id.map(find)
    mixed_components = set(audit.groupby('clone_component').filter(
        lambda group: group.label_reentrance.nunique() > 1).clone_component)
    audit['mixed_label_component'] = audit.clone_component.isin(mixed_components).astype(int)
    audit['first_in_component'] = (audit.contract_id == audit.clone_component).astype(int)
    audit['retained'] = ((audit.near_training == 0) & (audit.mixed_label_component == 0) &
                         (audit.first_in_component == 1)).astype(int)
    audit.to_csv(OUT / 'clone_audit.csv', index=False, lineterminator='\n')
    clean = predictions.merge(audit[['contract_id', 'retained']], on='contract_id', validate='one_to_one')
    clean = clean[clean.retained == 1]
    if clean.label_reentrance.nunique() != 2:
        raise ValueError('No two-class evaluation remains')
    clean.drop(columns='retained').to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n',
                                          float_format='%.10f')
    results = {name: BASE.metrics(clean.label_reentrance.to_numpy(dtype=int),
                                  clean[f'{name}_decision'].to_numpy(dtype=int))
               for name in ('original', 'gate_v2', 'gate_v3')}
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'input_predictions_sha256': fingerprint(PREDICTIONS),
              'clone_audit_sha256': fingerprint(OUT / 'clone_audit.csv'),
              'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'initial_sources': len(audit), 'training_functions_indexed': len(development),
              'near_training_sources': int(audit.near_training.sum()),
              'mixed_label_component_sources': int(audit.mixed_label_component.sum()),
              'duplicate_component_sources': int((audit.first_in_component == 0).sum()),
              'retained_sources': len(clean),
              'retained_positives': int(clean.label_reentrance.sum()),
              'results': results, 'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
