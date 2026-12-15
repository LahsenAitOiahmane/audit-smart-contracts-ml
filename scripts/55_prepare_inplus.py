"""Freeze a balanced candidate inventory from pinned InPlusLab reentrancy labels."""
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions

OUT = ROOT / 'experiments/inplus_reentrancy_v1'
CACHE = ROOT / '.tools/inplus'
LABELS = CACHE / 'reentrancy_information.csv'
TOOLS = ('oyente', 'mythril', 'securify1', 'securify2', 'smartian', 'sailfish')
OVERLAPS = ('experiments/scrubd_functions_v1/cd_cohort.csv',
            'experiments/scrubd_functions_v1/sd_cohort.csv',
            'experiments/source_transfer_v1/cohort.csv',
            'experiments/foscari_aggregated_inventory_v1/manifest.csv')


def candidate_rank(address):
    return hashlib.sha256(('inplus-v1:' + address.lower()).encode()).hexdigest()


def download(address, revision):
    target = CACHE / 'sources' / (address + '.sol')
    if not target.exists():
        url = (f'https://raw.githubusercontent.com/InPlusLab/ReentrancyStudy-Data/{revision}'
               f'/deduplicated_smart_contracts/{address}.sol')
        try:
            with urlopen(url, timeout=30) as response:
                content = response.read()
        except (HTTPError, URLError, TimeoutError):
            return address, None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return address, target.read_bytes()


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    if fingerprint(LABELS).lower() != protocol['labels_sha256']:
        raise ValueError('Pinned label CSV changed')
    labels = pd.read_csv(LABELS, dtype=str)
    if labels.address.duplicated().any():
        raise ValueError('Duplicate addresses in label CSV')
    positives = sorted(labels.loc[labels.true_positive == '1', 'address'].str.lower())
    flagged = labels[list(TOOLS)].eq('1').any(axis=1)
    negatives = labels.loc[(labels.true_positive == '0') & flagged, 'address'].str.lower().tolist()
    negatives.sort(key=lambda address: (candidate_rank(address), address))
    overlap = set()
    for relative in OVERLAPS:
        overlap.update(pd.read_csv(ROOT / relative).source_sha256)
    exclusions = []
    seen_hashes = set()

    def eligible(address, label, content):
        if not content:
            exclusions.append({'address': address, 'label_reentrance': label, 'reason': 'missing_or_empty_source'})
            return None
        digest = hashlib.sha256(content).hexdigest()
        if digest in overlap:
            exclusions.append({'address': address, 'label_reentrance': label, 'reason': 'exact_prior_source'})
            return None
        if digest in seen_hashes:
            exclusions.append({'address': address, 'label_reentrance': label, 'reason': 'duplicate_source'})
            return None
        functions = extract_functions(content)
        if not functions:
            exclusions.append({'address': address, 'label_reentrance': label, 'reason': 'no_named_functions'})
            return None
        seen_hashes.add(digest)
        return {'address': address, 'label_reentrance': label, 'source_sha256': digest,
                'source_bytes': len(content), 'named_functions': len(functions),
                'negative_rank': candidate_rank(address) if label == 0 else ''}

    selected = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for address, content in pool.map(lambda address: download(address, protocol['source_revision']), positives):
            row = eligible(address, 1, content)
            if row:
                selected.append(row)
        if not selected:
            raise ValueError('No eligible positives')
        target_negatives = len(selected)
        negative_count = 0
        for offset in range(0, len(negatives), 24):
            batch = negatives[offset:offset + 24]
            for address, content in pool.map(lambda address: download(address, protocol['source_revision']), batch):
                if negative_count >= target_negatives:
                    break
                row = eligible(address, 0, content)
                if row:
                    selected.append(row)
                    negative_count += 1
            if negative_count >= target_negatives:
                break
    if sum(row['label_reentrance'] == 0 for row in selected) != sum(row['label_reentrance'] == 1 for row in selected):
        raise ValueError('Insufficient eligible negatives')
    frame = pd.DataFrame(selected).sort_values(['label_reentrance', 'address'])
    excluded = pd.DataFrame(exclusions, columns=['address', 'label_reentrance', 'reason']).sort_values('address')
    frame.to_csv(OUT / 'manifest.csv', index=False, lineterminator='\n')
    excluded.to_csv(OUT / 'exclusions.csv', index=False, lineterminator='\n')
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'labels_sha256': fingerprint(LABELS), 'all_positive_labels': len(positives),
              'tool_flagged_negative_labels': len(negatives), 'selected': len(frame),
              'selected_positives': int(frame.label_reentrance.sum()),
              'selected_negatives': int((1 - frame.label_reentrance).sum()),
              'exclusion_counts': excluded.reason.value_counts().to_dict(),
              'manifest_sha256': fingerprint(OUT / 'manifest.csv'),
              'exclusions_sha256': fingerprint(OUT / 'exclusions.csv'),
              'limitations': protocol['limitations']}
    save_json(OUT / 'inventory.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
