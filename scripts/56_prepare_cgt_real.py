"""Select a source-level consistent, balanced eThor/Zeus CGT candidate cohort."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions

OUT = ROOT / 'experiments/cgt_real_transfer_v1'
CGT = ROOT / '.tools/cgt_upstream'
LABELS = CGT / 'consolidated.csv'
SOURCES = CGT / 'source'
OVERLAPS = ('experiments/scrubd_functions_v1/cd_cohort.csv',
            'experiments/scrubd_functions_v1/sd_cohort.csv',
            'experiments/source_transfer_v1/cohort.csv',
            'experiments/foscari_aggregated_inventory_v1/manifest.csv',
            'experiments/inplus_reentrancy_v1/manifest.csv')


def rank(dataset, fp_sol):
    return hashlib.sha256(f'cgt-real-v1:{dataset}:{fp_sol}'.encode()).hexdigest()


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    revision = subprocess.check_output(['git', '-C', str(CGT), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != protocol['source_revision'] or fingerprint(LABELS) != protocol['labels_sha256']:
        raise ValueError('Pinned CGT revision or labels changed')
    labels = pd.read_csv(LABELS, sep=';', dtype=str)
    reentrancy = labels[(labels.swc == '107') & labels.fp_sol.notna()]
    agreement = reentrancy.groupby('fp_sol').property_holds.nunique()
    consistent = set(agreement[agreement == 1].index)
    candidates = reentrancy[(reentrancy.fp_sol.isin(consistent)) &
                            (reentrancy.dataset.isin(['eThor', 'Zeus']))]
    candidates = candidates.assign(priority=candidates.dataset.map({'eThor': 0, 'Zeus': 1}))
    candidates = candidates.sort_values(['priority', 'fp_sol', 'id']).drop_duplicates('fp_sol')
    prior_hashes = set()
    for relative in OVERLAPS:
        prior_hashes.update(pd.read_csv(ROOT / relative).source_sha256)
    seen = set()
    selected = []
    excluded = []

    def eligible(row):
        path = SOURCES / (row.fp_sol + '.sol')
        if not path.exists():
            reason = 'missing_source'
        else:
            content = path.read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest in prior_hashes:
                reason = 'exact_prior_source'
            elif digest in seen:
                reason = 'duplicate_source'
            else:
                functions = extract_functions(content)
                reason = '' if functions else 'no_named_functions'
        if reason:
            excluded.append({'dataset': row.dataset, 'fp_sol': row.fp_sol,
                             'label_reentrance': int(row.property_holds == 't'), 'reason': reason})
            return None
        seen.add(digest)
        return {'dataset': row.dataset, 'fp_sol': row.fp_sol, 'contract_id': row.id,
                'label_reentrance': int(row.property_holds == 't'),
                'source_sha256': digest, 'source_bytes': len(content),
                'named_functions': len(functions), 'negative_rank': rank(row.dataset, row.fp_sol)
                if row.property_holds == 'f' else ''}

    for dataset in ('eThor', 'Zeus'):
        part = candidates[candidates.dataset == dataset]
        positives = part[part.property_holds == 't'].sort_values('fp_sol')
        negatives = part[part.property_holds == 'f'].copy()
        negatives['rank'] = negatives.fp_sol.map(lambda value: rank(dataset, value))
        negatives = negatives.sort_values(['rank', 'fp_sol'])
        count = 0
        for row in positives.itertuples(index=False):
            item = eligible(row)
            if item:
                selected.append(item)
                count += 1
        safe_count = 0
        for row in negatives.itertuples(index=False):
            if safe_count >= count:
                break
            item = eligible(row)
            if item:
                selected.append(item)
                safe_count += 1
        if safe_count != count or count == 0:
            raise ValueError(f'Cannot form balanced {dataset} cohort')
    frame = pd.DataFrame(selected).sort_values(['dataset', 'fp_sol'])
    excluded = pd.DataFrame(excluded, columns=['dataset', 'fp_sol', 'label_reentrance', 'reason'])
    excluded = excluded.sort_values(['dataset', 'fp_sol'])
    frame.to_csv(OUT / 'manifest.csv', index=False, lineterminator='\n')
    excluded.to_csv(OUT / 'exclusions.csv', index=False, lineterminator='\n')
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'labels_sha256': fingerprint(LABELS),
              'globally_conflicting_source_fingerprints': int((agreement > 1).sum()),
              'selected': len(frame),
              'by_dataset': {name: {'n': len(part), 'positives': int(part.label_reentrance.sum())}
                             for name, part in frame.groupby('dataset')},
              'exclusion_counts': excluded.reason.value_counts().to_dict(),
              'manifest_sha256': fingerprint(OUT / 'manifest.csv'),
              'exclusions_sha256': fingerprint(OUT / 'exclusions.csv'),
              'limitations': protocol['limitations']}
    save_json(OUT / 'inventory.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
