"""Freeze an unlabeled SmartBugs Wild pilot pool without model scores."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.protocols import fingerprint, save_json

OUT = ROOT / 'experiments/annotation_pilot_v1'
TREE = ROOT / '.tools/sbw_tree.json'
SALZANO = ROOT / '.tools/salzano/contracts'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    tree = json.loads(TREE.read_text(encoding='utf-8-sig'))
    if tree['truncated'] or tree['sha'] != protocol['contracts_tree_sha']:
        raise ValueError('Wild contracts tree changed or is incomplete')
    known = {path.stem.casefold() for directory in SALZANO.iterdir() if directory.is_dir()
             for path in directory.glob('*.sol')}
    candidates = []
    for item in tree['tree']:
        name = item['path']
        if item['type'] != 'blob' or not name.endswith('.sol') or not 2000 <= item['size'] <= 30000:
            continue
        if Path(name).stem.casefold() in known:
            continue
        rank = hashlib.sha256(('annotation-pilot-v1|' + name).encode()).hexdigest()
        candidates.append({'filename': name, 'blob_sha': item['sha'], 'bytes': item['size'],
                           'selection_rank': rank})
    frame = pd.DataFrame(candidates).sort_values(['selection_rank', 'filename']).head(160)
    if len(frame) != 160:
        raise ValueError('Insufficient candidate sources')
    frame.to_csv(OUT / 'candidate_manifest.csv', index=False, lineterminator='\n')
    result = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'tree_sha': tree['sha'], 'tree_entries': len(tree['tree']),
              'excluded_known_addresses': len(known),
              'eligible_after_size_and_address_filter': len(candidates),
              'candidates': len(frame),
              'candidate_manifest_sha256': fingerprint(OUT / 'candidate_manifest.csv'),
              'note': 'Unlabeled metadata only; no source text, vulnerability label or model score inspected.'}
    save_json(OUT / 'selection.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
