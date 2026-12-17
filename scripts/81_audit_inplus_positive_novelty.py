"""Measure whether InPlus manually flagged positives add independent families."""
import hashlib
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.clones import CloneIndex, shingles, similarity
from scripts_b.protocols import fingerprint, save_json

MIXED = importlib.import_module('scripts.64_prepare_mixed_source')
OUT = ROOT / 'experiments/inplus_reentrancy_v1'


def source_shingles(raw):
    tokens = MIXED.tokens(raw)
    return shingles(tokens) if tokens else None


def main():
    prior_inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    if fingerprint(OUT / 'manifest.csv') != prior_inventory['manifest_sha256']:
        raise ValueError('Frozen InPlus manifest changed')
    frame = pd.read_csv(OUT / 'manifest.csv', dtype=str)
    positive = frame.loc[frame.label_reentrance == '1'].sort_values('address')
    values = {}
    for row in positive.itertuples(index=False):
        raw = (ROOT / '.tools/inplus/sources' / (row.address + '.sol')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.source_sha256:
            raise ValueError(f'InPlus source hash changed: {row.address}')
        values[row.address] = source_shingles(raw)
    parent = {address: address for address in values}

    def root(address):
        while parent[address] != address:
            address = parent[address]
        return address

    addresses = sorted(values)
    for i, left in enumerate(addresses):
        for right in addresses[i + 1:]:
            if similarity(values[left], values[right]) >= .90:
                a, b = root(left), root(right)
                parent[max(a, b)] = min(a, b)

    known = CloneIndex()
    roles = pd.read_csv(ROOT / 'experiments/mixed_source_v1/roles.csv', dtype=str)
    for row in roles.itertuples(index=False):
        raw = (ROOT / row.source_path).read_bytes()
        shingle = source_shingles(raw)
        if shingle is not None:
            known.insert('mixed/' + row.id, shingle)
    salzano_count = 0
    for path in sorted((ROOT / '.tools/salzano/contracts').glob('*/*.sol')):
        shingle = source_shingles(path.read_bytes())
        if shingle is not None:
            known.insert('salzano/' + path.parent.name + '/' + path.stem, shingle)
            salzano_count += 1
    rows = []
    for row in positive.itertuples(index=False):
        matches, _, _ = known.matches(values[row.address])
        best = max(matches, key=lambda item: item[1]) if matches else None
        rows.append({'address': row.address, 'source_sha256': row.source_sha256,
                     'family_representative': root(row.address),
                     'family_size': sum(root(other) == root(row.address) for other in addresses),
                     'near_known_count': len(matches),
                     'best_known_id': best[0] if best else '',
                     'best_known_similarity': round(best[1], 4) if best else '',
                     'eligible_new_family': not matches})
    result = pd.DataFrame(rows)
    path = OUT / 'positive_novelty_audit.csv'
    result.to_csv(path, index=False, lineterminator='\n')
    families = result.groupby('family_representative').eligible_new_family.all()
    save_json(OUT / 'positive_novelty_inventory.json', {
        'manifest_sha256': prior_inventory['manifest_sha256'],
        'audit_sha256': fingerprint(path),
        'manual_positive_sources': len(result),
        'positive_clone_families': len(families),
        'families_without_near_known_source': int(families.sum()),
        'sources_near_known': int((result.near_known_count > 0).sum()),
        'known_mixed_sources': len(roles), 'known_salzano_sources': salzano_count,
        'clone_rule': 'token 8-shingle Jaccard >= 0.90; near-known retrieval uses MinHash LSH and may miss pairs',
        'interpretation': 'Exploratory development-source novelty audit, not a new held-out benchmark or proof of source-level vulnerability.',
    })
    print((OUT / 'positive_novelty_inventory.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
