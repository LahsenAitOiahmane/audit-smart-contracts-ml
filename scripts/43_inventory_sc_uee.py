"""Prepare the SC_UEE reentrancy cohort without inspecting model outputs."""
import hashlib
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.clones import CloneIndex, shingles
from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import remove_comments

SOURCE = ROOT / '.tools/sc_uee'
ZIP = SOURCE / 'overlapping_contracts_NoAddress.zip'
SCRUBD = ROOT / '.tools/scrubd/SCRUBD-CD/data/solidity_codes'
OUT = ROOT / 'experiments/sc_uee_external_v1'


def tokens(code):
    return re.findall(r'[A-Za-z_]\w*|\d+|[^\s]', remove_comments(code))


def normalized(source):
    return hashlib.sha256(''.join(remove_comments(source.decode('utf-8', 'replace')).split()).encode()).hexdigest()


def main():
    revision = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    roles = pd.read_csv(ROOT / 'experiments/scrubd_real_v2/roles.csv', dtype={'id': str})
    cohort = pd.read_csv(ROOT / 'experiments/scrubd_functions_v1/cd_cohort.csv', dtype={'id': str})
    if set(roles.id) != set(cohort.id):
        raise ValueError('SCRUBD cohort and roles differ')
    index = CloneIndex()
    training_files = set(roles.loc[roles.role != 'test', 'source_file'])
    for filename in sorted(training_files):
        source = (SCRUBD / filename).read_bytes()
        for i, fn in enumerate(extract_functions(source)):
            words = tokens(fn.code)
            if len(words) >= 40:
                index.insert(f'{filename}/{i}', shingles(words))
    original_sources = {normalized((SCRUBD / filename).read_bytes())
                        for filename in sorted(set(roles.source_file))}
    prefix = 'overlapping_contracts_NoAddress/RE_sourcecode/'
    rows, exclusions = [], []
    seen = set()
    with zipfile.ZipFile(ZIP) as archive:
        entries = sorted(name for name in archive.namelist()
                         if name.startswith(prefix) and name.lower().endswith('.sol')
                         and not name.startswith('__MACOSX/'))
        for name in entries:
            parts = name[len(prefix):].split('/')
            if len(parts) != 2 or parts[0] not in ('exploitable', 'unexploitable'):
                raise ValueError(f'Unexpected RE member: {name}')
            label = int(parts[0] == 'exploitable')
            source = archive.read(name)
            digest = normalized(source)
            functions = extract_functions(source)
            reason = ''
            if not functions:
                reason = 'no_named_functions'
            elif digest in original_sources:
                reason = 'exact_scrubd_source_overlap'
            elif digest in seen:
                reason = 'duplicate_external_source'
            else:
                for fn in functions:
                    words = tokens(fn.code)
                    if len(words) >= 40 and index.matches(shingles(words))[0]:
                        reason = 'near_scrubd_training_function_clone'
                        break
            if reason:
                exclusions.append({'id': name, 'label_reentrance': label, 'reason': reason})
                continue
            seen.add(digest)
            rows.append({'id': name, 'label_reentrance': label,
                         'source_sha256': hashlib.sha256(source).hexdigest(),
                         'normalized_sha256': digest, 'named_functions': len(functions)})
    if len(rows) + len(exclusions) != len(entries):
        raise ValueError('Incomplete SC_UEE inventory')
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / 'cohort.csv', index=False, lineterminator='\n')
    pd.DataFrame(exclusions, columns=['id', 'label_reentrance', 'reason']).to_csv(
        OUT / 'exclusions.csv', index=False, lineterminator='\n')
    summary = {'source_repository': '1052445594/SC_UEE', 'source_revision': revision,
               'zip_sha256': hashlib.sha256(ZIP.read_bytes()).hexdigest(),
               'total_re_files': len(entries), 'retained': len(rows),
               'retained_positive': sum(row['label_reentrance'] for row in rows),
               'excluded': len(exclusions),
               'exclusions_by_reason': pd.DataFrame(exclusions).reason.value_counts().to_dict()
               if exclusions else {},
               'cohort_sha256': fingerprint(OUT / 'cohort.csv'),
               'exclusions_sha256': fingerprint(OUT / 'exclusions.csv'),
               'note': 'Inventory only; no model score or decision was computed.'}
    save_json(OUT / 'inventory.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
