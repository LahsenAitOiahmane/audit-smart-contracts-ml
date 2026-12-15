"""Remove training-function overlaps and duplicate sources from CGT candidates."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.clones import CloneIndex, shingles
from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import remove_comments

OUT = ROOT / 'experiments/cgt_real_transfer_v1'
MANIFEST = OUT / 'manifest.csv'
CGT = ROOT / '.tools/cgt_upstream'
CD = ROOT / 'experiments/scrubd_functions_v1/cd_cohort.csv'
ROLES = ROOT / 'experiments/scrubd_real_v2/roles.csv'
CD_SOURCES = ROOT / '.tools/scrubd/SCRUBD-CD/data/solidity_codes'


def tokens(code):
    return re.findall(r'[A-Za-z_]\w*|\d+|[^\s]', remove_comments(code))


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    if fingerprint(MANIFEST) != inventory['manifest_sha256']:
        raise ValueError('Candidate manifest changed')
    revision = subprocess.check_output(['git', '-C', str(CGT), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != protocol['source_revision']:
        raise ValueError('CGT revision changed')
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
    manifest = pd.read_csv(MANIFEST, dtype={'fp_sol': str}).sort_values('fp_sol')
    parent = {value: value for value in manifest.fp_sol}

    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    source_index = CloneIndex()
    rows = []
    for row in manifest.itertuples(index=False):
        source = (CGT / 'source' / (row.fp_sol + '.sol')).read_bytes()
        if hashlib.sha256(source).hexdigest() != row.source_sha256:
            raise ValueError(f'Source changed: {row.fp_sol}')
        values = shingles(tokens(source.decode('utf-8', 'replace')))
        matches, signature, digest = source_index.matches(values)
        for match, _ in matches:
            union(row.fp_sol, match)
        source_index.insert(row.fp_sol, values, signature, digest)
        training_matches = set()
        for fn in extract_functions(source):
            candidates, _, _ = train_index.matches(shingles(tokens(fn.code)))
            training_matches.update(key for key, _ in candidates)
        rows.append({'dataset': row.dataset, 'fp_sol': row.fp_sol,
                     'label_reentrance': int(row.label_reentrance),
                     'near_training': int(bool(training_matches)),
                     'training_match_count': len(training_matches)})
    audit = pd.DataFrame(rows)
    audit['clone_component'] = audit.fp_sol.map(find)
    mixed = set(audit.groupby('clone_component').filter(
        lambda group: group.label_reentrance.nunique() > 1).clone_component)
    audit['mixed_label_component'] = audit.clone_component.isin(mixed).astype(int)
    audit['first_in_component'] = (audit.fp_sol == audit.clone_component).astype(int)
    audit['retained'] = ((audit.near_training == 0) & (audit.mixed_label_component == 0) &
                         (audit.first_in_component == 1)).astype(int)
    audit.to_csv(OUT / 'clone_audit.csv', index=False, lineterminator='\n')
    clean = manifest.merge(audit[['fp_sol', 'retained']], on='fp_sol', validate='one_to_one')
    clean = clean[clean.retained == 1].drop(columns='retained').sort_values(['dataset', 'fp_sol'])
    clean.to_csv(OUT / 'clean_manifest.csv', index=False, lineterminator='\n')
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'initial_sources': len(manifest), 'training_functions_indexed': len(development),
              'near_training_sources': int(audit.near_training.sum()),
              'mixed_label_component_sources': int(audit.mixed_label_component.sum()),
              'duplicate_component_sources': int((audit.first_in_component == 0).sum()),
              'retained_sources': len(clean),
              'by_dataset': {name: {'n': len(part), 'positives': int(part.label_reentrance.sum())}
                             for name, part in clean.groupby('dataset')},
              'clone_audit_sha256': fingerprint(OUT / 'clone_audit.csv'),
              'clean_manifest_sha256': fingerprint(OUT / 'clean_manifest.csv'),
              'limitations': protocol['limitations']}
    save_json(OUT / 'clone_summary.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
