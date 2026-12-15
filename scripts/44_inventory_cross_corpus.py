"""Freeze Foscari RSD and Fürst source cohorts before SCRUBD model scoring."""
import hashlib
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

SCRUBD = ROOT / '.tools/scrubd/SCRUBD-CD/data/solidity_codes'
FUERST = ROOT / '.tools/fuerst'
RSD = ROOT / '.tools/foscari/benchmarks/RSD/src'
OUT = ROOT / 'experiments/source_transfer_v1'


def tokens(code):
    return re.findall(r'[A-Za-z_]\w*|\d+|[^\s]', remove_comments(code))


def normalized(source):
    text = remove_comments(source.decode('utf-8', 'replace'))
    return hashlib.sha256(''.join(text.split()).encode()).hexdigest()


def main():
    roles = pd.read_csv(ROOT / 'experiments/scrubd_real_v2/roles.csv', dtype={'id': str})
    index = CloneIndex()
    for filename in sorted(set(roles.loc[roles.role != 'test', 'source_file'])):
        for i, fn in enumerate(extract_functions((SCRUBD / filename).read_bytes())):
            words = tokens(fn.code)
            if len(words) >= 40:
                index.insert(f'{filename}/{i}', shingles(words))
    originals = {normalized((SCRUBD / filename).read_bytes())
                 for filename in sorted(set(roles.source_file))}
    fuerst = pd.read_csv(ROOT / 'experiments/fuerst_external_v1/predictions.csv', dtype={'id': str})
    rsd = pd.read_csv(ROOT / 'experiments/source_rule_v1/predictions.csv', dtype={'id': str})
    items = []
    for _, row in fuerst.iterrows():
        items.append(('fuerst', row.id, row.template, int(row.label_reentrance),
                      row.source_sha256, FUERST / row.id))
    for _, row in rsd.loc[rsd.cohort == 'RSD'].iterrows():
        items.append(('rsd', row.id, row.family, int(row.label_reentrance),
                      row.source_sha256, RSD / (row.id.removeprefix('rsd/') + '.sol')))
    rows, exclusions = [], []
    for dataset, item_id, group, label, expected_hash, path in sorted(items):
        source = path.read_bytes()
        source_hash = hashlib.sha256(source).hexdigest()
        if source_hash != expected_hash:
            raise ValueError(f'Source changed: {path}')
        functions = extract_functions(source)
        reason = ''
        if not functions:
            reason = 'no_named_functions'
        elif normalized(source) in originals:
            reason = 'exact_scrubd_source_overlap'
        else:
            for fn in functions:
                words = tokens(fn.code)
                if len(words) >= 40 and index.matches(shingles(words))[0]:
                    reason = 'near_scrubd_training_function_clone'
                    break
        record = {'dataset': dataset, 'id': item_id, 'group': group,
                  'label_reentrance': label, 'source_sha256': source_hash,
                  'named_functions': len(functions)}
        if reason:
            exclusions.append({**record, 'reason': reason})
        else:
            rows.append(record)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / 'cohort.csv', index=False, lineterminator='\n')
    pd.DataFrame(exclusions, columns=list(rows[0]) + ['reason']).to_csv(
        OUT / 'exclusions.csv', index=False, lineterminator='\n')
    summary = {'source_model_sha256': fingerprint(ROOT / 'experiments/scrubd_real_v2/model.joblib'),
               'source_roles_sha256': fingerprint(ROOT / 'experiments/scrubd_real_v2/roles.csv'),
               'fuerst_input_sha256': fingerprint(ROOT / 'experiments/fuerst_external_v1/predictions.csv'),
               'rsd_input_sha256': fingerprint(ROOT / 'experiments/source_rule_v1/predictions.csv'),
               'candidate_count': len(items), 'retained': len(rows), 'excluded': len(exclusions),
               'cohort_sha256': fingerprint(OUT / 'cohort.csv'),
               'exclusions_sha256': fingerprint(OUT / 'exclusions.csv'),
               'by_dataset': {kind: {'retained': sum(row['dataset'] == kind for row in rows),
                                    'positives': sum(row['dataset'] == kind and row['label_reentrance']
                                                     for row in rows)} for kind in ('fuerst', 'rsd')},
               'exclusions_by_reason': pd.DataFrame(exclusions).reason.value_counts().to_dict()
               if exclusions else {},
               'note': 'Inventory only; no model score or decision was computed.'}
    save_json(OUT / 'inventory.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
