"""Find source-verified Sereum attack cases novel to prior project corpora."""
import hashlib
import importlib
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.clones import CloneIndex, shingles
from scripts_b.protocols import fingerprint, save_json

MIXED = importlib.import_module('scripts.64_prepare_mixed_source')
OUT = ROOT / 'experiments/sereum_attacks_v1'
CACHE = ROOT / '.tools/sereum/sources'
SBW_TREE = ROOT / '.tools/sbw_tree.json'
SBW_REVISION = '91ec17573d3e0f42cc7d4a6d2883b941901c26e5'
SBW_TREE_SHA = 'ebae91399ca76fa7ae37eb9c9f3ff9a5d6eae987'
SEREUM_REVISION = 'edefcfe4681ca9a9bab210057730009de64b2f3b'
SEREUM_LABEL_SHA = '217339f2f97cca2e2a30b36efd897069ecee38c1c491c5ea55748ec9d3ffc143'


def parse_labels(raw):
    records = []
    current = None
    for line in raw.decode('utf-8').splitlines():
        found = re.fullmatch(r'(0x[0-9A-Fa-f]{40}):', line)
        if found:
            current = {'address': found.group(1).lower()}
            records.append(current)
        elif current is not None and line.strip().startswith('name:'):
            current['name'] = line.split(':', 1)[1].strip().strip('"')
        elif current is not None and line.strip().startswith('attack:'):
            current['attack'] = line.split(':', 1)[1].strip().strip('"')
    if any(set(row) != {'address', 'name', 'attack'} for row in records):
        raise ValueError('Unexpected Sereum label syntax')
    return records


def source_shingles(raw):
    tokens = MIXED.tokens(raw)
    return shingles(tokens) if tokens else None


def source_for(address, blob_sha):
    path = CACHE / (address + '.sol')
    url = f'https://raw.githubusercontent.com/smartbugs/smartbugs-wild/{SBW_REVISION}/contracts/{address}.sol'
    if path.exists():
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=30) as response:
            raw = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    actual = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if actual != blob_sha:
        raise ValueError(f'SmartBugs Wild blob changed: {address}')
    return raw, url


def main():
    labels_path = ROOT / '.tools/sereum/contracts.yaml'
    if fingerprint(labels_path) != SEREUM_LABEL_SHA:
        raise ValueError('Sereum labels changed')
    labels = parse_labels(labels_path.read_bytes())
    tree = json.loads(SBW_TREE.read_text(encoding='utf-8'))
    if tree['sha'] != SBW_TREE_SHA or tree['truncated']:
        raise ValueError('SmartBugs Wild tree changed or incomplete')
    blobs = {row['path'].lower(): row for row in tree['tree'] if row['type'] == 'blob'}
    known = CloneIndex()
    mixed = pd.read_csv(ROOT / 'experiments/mixed_source_v1/roles.csv', dtype=str)
    for row in mixed.itertuples(index=False):
        values = source_shingles((ROOT / row.source_path).read_bytes())
        if values is not None:
            known.insert('mixed/' + row.id, values)
    salzano_count = 0
    for path in sorted((ROOT / '.tools/salzano/contracts').glob('*/*.sol')):
        values = source_shingles(path.read_bytes())
        if values is not None:
            known.insert('salzano/' + path.parent.name + '/' + path.stem, values)
            salzano_count += 1
    inplus = pd.read_csv(ROOT / 'experiments/inplus_reentrancy_v1/manifest.csv', dtype=str)
    for row in inplus.itertuples(index=False):
        values = source_shingles((ROOT / '.tools/inplus/sources' / (row.address + '.sol')).read_bytes())
        if values is not None:
            known.insert('inplus/' + row.address, values)
    novel = CloneIndex()
    rows = []
    for label in labels:
        if label['attack'] != 'Yes':
            continue
        address = label['address']
        blob = blobs.get(address + '.sol')
        if blob is None:
            rows.append({'address': address, 'name': label['name'], 'attack': 'Yes',
                         'reason': 'source_absent_from_pinned_wild_tree'})
            continue
        raw, url = source_for(address, blob['sha'])
        values = source_shingles(raw)
        if values is None:
            reason, prior, neighbor = 'empty_tokens', [], []
        else:
            prior, _, _ = known.matches(values)
            neighbor, _, _ = novel.matches(values)
            reason = ('near_known_source' if prior else
                      'near_selected_attack' if neighbor else 'novel_candidate')
            if reason == 'novel_candidate':
                novel.insert(address, values)
        rows.append({'address': address, 'name': label['name'], 'attack': 'Yes',
                     'source_url': url, 'source_sha256': hashlib.sha256(raw).hexdigest(),
                     'blob_sha': blob['sha'], 'source_bytes': len(raw),
                     'reason': reason, 'best_prior_id': prior[0][0] if prior else '',
                     'best_prior_similarity': round(prior[0][1], 4) if prior else '',
                     'selected_neighbor': neighbor[0][0] if neighbor else ''})
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).sort_values('address')
    path = OUT / 'attacked_source_inventory.csv'
    frame.to_csv(path, index=False, lineterminator='\n')
    save_json(OUT / 'results.json', {
        'sereum_revision': SEREUM_REVISION, 'sereum_labels_sha256': SEREUM_LABEL_SHA,
        'wild_revision': SBW_REVISION, 'wild_tree_sha': SBW_TREE_SHA,
        'inventory_sha256': fingerprint(path),
        'sereum_contracts': len(labels), 'verified_attack_labels': sum(r['attack'] == 'Yes' for r in labels),
        'reason_counts': frame.reason.value_counts().to_dict(),
        'known_mixed_sources': len(mixed), 'known_salzano_sources': salzano_count,
        'known_inplus_sources': len(inplus),
        'interpretation': 'Attack labels identify development candidates; source correspondence and exploit path require case review. No held-out model evaluation.',
    })
    print((OUT / 'results.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
