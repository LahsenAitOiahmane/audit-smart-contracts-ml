"""Prepare manually labeled development sources while sealing real-world test labels."""
import csv
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.clones import CloneIndex, shingles
from scripts_b.protocols import fingerprint, save_json

MIXED = importlib.import_module('scripts.64_prepare_mixed_source')
OUT = ROOT / 'experiments/salzano_transfer_v1'
UPSTREAM = ROOT / '.tools/salzano'
DIRECTORIES = {
    'smartbugs_curated': 'contracts/smartbugs_curated',
    'zeus_safe': 'contracts/zeus_safe_contracts',
    'zeus_vulnerable': 'contracts/zeus_vulnerable_contracts',
    'smartbugs_results': 'contracts/sb_results_contracts',
}


def source_path(origin, contract):
    if origin not in DIRECTORIES or '/' in contract or '\\' in contract:
        raise ValueError('Unexpected source location')
    return UPSTREAM / DIRECTORIES[origin] / (contract + '.sol')


def source_values(path):
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), shingles(MIXED.tokens(raw))


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    revision = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != protocol['revision']:
        raise ValueError('Replication package revision changed')
    annotations = UPSTREAM / 'csvs/sample_of_interest.csv'
    annotation_hash = fingerprint(annotations)
    test_rows, dev_by_key = [], {}
    with annotations.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            origin, contract = row['label'], row['contract']
            if origin == 'smartbugs_results':
                # The tag column is intentionally never accessed here.
                test_rows.append({'origin': origin, 'contract': contract})
            elif origin in DIRECTORIES:
                key = (origin, contract)
                positive = int('reentrancy' in row['tag'].lower())
                dev_by_key[key] = max(dev_by_key.get(key, 0), positive)
            else:
                raise ValueError(f'Unexpected origin: {origin}')
    if len({row['contract'] for row in test_rows}) != len(test_rows):
        raise ValueError('Repeated held-out contract key')
    prior = pd.read_csv(ROOT / 'experiments/mixed_source_v1/roles.csv', dtype={'id': str})
    prior_index = CloneIndex()
    for row in prior.itertuples(index=False):
        digest, values = source_values(ROOT / row.source_path)
        if digest != row.source_sha256:
            raise ValueError(f'Prior development source changed: {row.id}')
        prior_index.insert(row.id, values)
    held_index = CloneIndex()
    test_manifest = []
    for row in sorted(test_rows, key=lambda item: item['contract']):
        path = source_path(row['origin'], row['contract'])
        if not path.exists():
            test_manifest.append({'id': row['contract'], 'source_path': '',
                                  'source_sha256': '', 'clone_group': '', 'role': 'missing_source'})
            continue
        digest, values = source_values(path)
        prior_matches = prior_index.matches(values)[0]
        held_matches, signature, exact = held_index.matches(values)
        group = held_matches[0][0] if held_matches else row['contract']
        role = ('near_prior_development' if prior_matches else
                'duplicate_held_out' if held_matches else 'held_out')
        test_manifest.append({'id': row['contract'],
                              'source_path': str(path.relative_to(ROOT)).replace('\\', '/'),
                              'source_sha256': digest, 'clone_group': group, 'role': role})
        held_index.insert(row['contract'], values, signature, exact)
    test_frame = pd.DataFrame(test_manifest)
    test_frame.to_csv(OUT / 'held_out_manifest.csv', index=False, lineterminator='\n')
    if (test_frame.role == 'held_out').sum() < 50:
        raise ValueError('Too few held-out sources')
    dev_rows = [{'origin': origin, 'contract': contract, 'label_reentrance': label}
                for (origin, contract), label in sorted(dev_by_key.items())]
    manual_index = CloneIndex()
    manual = []
    for row in sorted(dev_rows, key=lambda item: (item['origin'], item['contract'])):
        path = source_path(row['origin'], row['contract'])
        if not path.exists():
            manual.append({**row, 'source_path': '', 'source_sha256': '',
                           'prior_matches': '', 'reason': 'missing_source'})
            continue
        digest, values = source_values(path)
        held_matches = held_index.matches(values)[0]
        prior_matches = prior_index.matches(values)[0]
        manual_matches, signature, exact = manual_index.matches(values)
        reason = ('near_held_out' if held_matches else
                  'near_manual_development' if manual_matches else
                  'replaces_prior_clone' if prior_matches else 'retained')
        manual.append({**row, 'source_path': str(path.relative_to(ROOT)).replace('\\', '/'),
                       'source_sha256': digest,
                       'prior_matches': '|'.join(key for key, _ in prior_matches),
                       'reason': reason})
        manual_index.insert(row['origin'] + '/' + row['contract'], values, signature, exact)
    audit = pd.DataFrame(manual)
    audit.to_csv(OUT / 'development_audit.csv', index=False, lineterminator='\n')
    selected = audit[audit.reason.isin(['retained', 'replaces_prior_clone'])].copy()
    selected.insert(0, 'id', selected.origin + '/' + selected.contract)
    selected.drop(columns=['contract', 'reason'], inplace=True)
    if selected.label_reentrance.nunique() != 2 or selected.label_reentrance.value_counts().min() < 10:
        raise ValueError('Insufficient manually labeled development positives')
    selected.to_csv(OUT / 'manual_development.csv', index=False, lineterminator='\n')
    inventory = {
        'protocol_sha256': fingerprint(OUT / 'protocol.json'),
        'annotations_sha256': annotation_hash,
        'held_out_manifest_sha256': fingerprint(OUT / 'held_out_manifest.csv'),
        'development_audit_sha256': fingerprint(OUT / 'development_audit.csv'),
        'manual_development_sha256': fingerprint(OUT / 'manual_development.csv'),
        'held_out_roles': test_frame.role.value_counts().to_dict(),
        'development_reasons': audit.reason.value_counts().to_dict(),
        'manual_development_n': len(selected),
        'manual_development_positives': int(selected.label_reentrance.sum()),
        'prior_roles_replaced': len({key for matches in selected.prior_matches.dropna()
                                     for key in matches.split('|') if key}),
        'note': 'Held-out tags were ignored; no held-out labels or scores are in these files.'
    }
    save_json(OUT / 'inventory.json', inventory)
    print(json.dumps(inventory, indent=2))


if __name__ == '__main__':
    main()
