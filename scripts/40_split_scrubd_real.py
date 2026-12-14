"""Freeze SCRUBD/CD roles with source-file and near-clone disjointness."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scripts_b.clones import CloneIndex, shingles
from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import remove_comments

SOURCE = ROOT / '.tools/scrubd'
OLD = ROOT / 'experiments/scrubd_functions_v1'
OUT = ROOT / 'experiments/scrubd_real_v2'


def main():
    revision = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != '9dba1928d4aea9a5d27014e5f31a8ed0b703f711':
        raise ValueError('SCRUBD revision changed')
    cohort = pd.read_csv(OLD / 'cd_cohort.csv', dtype={'id': str, 'source_file': str})
    if fingerprint(OLD / 'cd_cohort.csv') != json.loads((OLD / 'inventory.json').read_text())['CD']['cohort_sha256']:
        raise ValueError('Function cohort changed')
    parent = {name: name for name in cohort.source_file.unique()}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(left, right):
        a, b = find(left), find(right)
        if a != b:
            parent[max(a, b)] = min(a, b)

    index = CloneIndex()
    id_to_file = {}
    for filename, subset in cohort.groupby('source_file', sort=True):
        source = (SOURCE / 'SCRUBD-CD/data/solidity_codes' / filename).read_bytes()
        functions = {(fn.contract, fn.name, fn.start_line): fn for fn in extract_functions(source)}
        for _, row in subset.iterrows():
            fn = functions[(row.contract, row['function'], int(row.start_line))]
            tokens = re.findall(r'[A-Za-z_]\w*|\d+|[^\s]', remove_comments(fn.code))
            values = shingles(tokens)
            matches, signature, digest = index.matches(values)
            for match, _ in matches:
                union(filename, id_to_file[match])
            index.insert(row.id, values, signature, digest)
            id_to_file[row.id] = filename
    cohort['clone_component'] = cohort.source_file.map(find)
    folds = np.full(len(cohort), -1)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=43)
    for fold, (_, test) in enumerate(splitter.split(cohort, cohort.label_reentrance,
                                                    cohort.clone_component)):
        folds[test] = fold
    if np.any(folds < 0):
        raise ValueError('Incomplete split')
    cohort['role'] = np.where(folds == 0, 'test', np.where(folds == 1, 'calibration', 'train'))
    if cohort.groupby('clone_component').role.nunique().max() != 1:
        raise ValueError('Clone component crossed role boundary')
    OUT.mkdir(parents=True, exist_ok=True)
    roles = cohort[['id', 'source_file', 'label_reentrance', 'function_sha256',
                    'clone_component', 'role']]
    roles.to_csv(OUT / 'roles.csv', index=False, lineterminator='\n')
    summary = {'source_revision': revision,
               'source_cohort_sha256': fingerprint(OLD / 'cd_cohort.csv'),
               'roles_sha256': fingerprint(OUT / 'roles.csv'),
               'near_clone_jaccard': .9, 'token_shingle_width': 8,
               'n_components': int(cohort.clone_component.nunique()),
               'counts': {role: {'n': len(part), 'positives': int(part.label_reentrance.sum()),
                                'source_files': int(part.source_file.nunique())}
                          for role, part in roles.groupby('role')}}
    save_json(OUT / 'split_summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
