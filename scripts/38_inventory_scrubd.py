"""Inventory parseable SCRUBD function labels before classifier evaluation."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions, match_function

SOURCE = ROOT / '.tools/scrubd'
OUT = ROOT / 'experiments/scrubd_functions_v1'


def inventory(kind: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = SOURCE / f'SCRUBD-{kind}' / 'data'
    labels = pd.read_csv(data / 'labels.csv', dtype={'Smart Contract': str, 'Function Name': str})
    rows, exclusions = [], []
    for address, group in labels.groupby('Smart Contract', sort=True):
        filename = address if address.endswith('.sol') else f'{address}.sol'
        path = data / 'solidity_codes' / filename
        source = path.read_bytes() if path.exists() else None
        functions = extract_functions(source) if source is not None else []
        for _, item in group.iterrows():
            label_name = str(item['Function Name'])
            key = f'{kind}/{address}/{label_name}'
            if source is None:
                exclusions.append({'id': key, 'reason': 'source_file_missing'})
                continue
            match, reason = match_function(functions, label_name, require_contract=kind == 'CD')
            if reason:
                exclusions.append({'id': key, 'reason': reason})
                continue
            rows.append({'id': key, 'source_file': filename, 'label_name': label_name,
                         'label_reentrance': int(item.RE), 'contract': match.contract,
                         'function': match.name, 'start_line': match.start_line,
                         'source_sha256': hashlib.sha256(source).hexdigest(),
                         'function_sha256': hashlib.sha256(match.code.encode()).hexdigest()})
    return pd.DataFrame(rows), pd.DataFrame(exclusions, columns=['id', 'reason'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    revision = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    summary = {'source_repository': 'sujeetc/SCRUBD', 'source_revision': revision,
               'note': 'Inventory only; no model or rule predictions are read or scored.'}
    for kind in ('SD', 'CD'):
        rows, exclusions = inventory(kind)
        rows.to_csv(OUT / f'{kind.lower()}_cohort.csv', index=False, lineterminator='\n')
        exclusions.to_csv(OUT / f'{kind.lower()}_exclusions.csv', index=False, lineterminator='\n')
        summary[kind] = {'matched': len(rows), 'excluded': len(exclusions),
                         'labels': len(rows) + len(exclusions),
                         'matched_positive': int(rows.label_reentrance.sum()),
                         'exclusions_by_reason': exclusions.reason.value_counts().to_dict(),
                         'cohort_sha256': fingerprint(OUT / f'{kind.lower()}_cohort.csv'),
                         'exclusions_sha256': fingerprint(OUT / f'{kind.lower()}_exclusions.csv')}
    save_json(OUT / 'inventory.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
