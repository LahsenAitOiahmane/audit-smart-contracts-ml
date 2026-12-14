"""Inventory the manually verified aggregated dataset without selecting a model."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from scripts_b.protocols import save_json, fingerprint

REVISION = 'd7c9496121931cff7c55b2047d18fb048fefe2cb'
SOURCE = ROOT / '.tools/foscari'
OUT = ROOT / 'experiments/foscari_aggregated_inventory_v1'


def main():
    current = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    if current != REVISION:
        raise ValueError('Foscari revision differs from inventory specification')
    base = SOURCE / 'benchmarks/aggregated-benchmark'
    rows = []
    for label, value in [('reentrant', 1), ('safe', 0)]:
        src = base / 'src' / label
        bins = base / 'bins' / label
        available = {p.name.removesuffix('_REENTRANT').removesuffix('_SAFE'): p
                     for p in bins.iterdir() if p.is_dir()}
        for file in sorted(src.glob('*.sol')):
            folder = available.get(file.stem)
            artifacts = sorted(folder.glob('*.hex')) if folder else []
            rows.append({'contract_id': file.stem, 'label_reentrance': value,
                         'source_sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
                         'compiled_artifact_count': len(artifacts),
                         'has_compiled_artifact': bool(artifacts),
                         'single_artifact': len(artifacts) == 1,
                         'origin': next((tag for tag in ['_cgt', '_hg', '_rs'] if file.stem.endswith(tag)), 'other')})
    frame = pd.DataFrame(rows).sort_values(['label_reentrance', 'contract_id']).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / 'manifest.csv', index=False, lineterminator='\n')
    summary = {'source_revision': REVISION,
               'readme_claim': {'n': 436, 'reentrant': 122, 'safe': 314},
               'checked_out_source_files': len(frame),
               'source_labels': {'reentrant': int(frame.label_reentrance.sum()),
                                 'safe': int((1-frame.label_reentrance).sum())},
               'with_compiled_artifact': int(frame.has_compiled_artifact.sum()),
               'with_single_compiled_artifact': int(frame.single_artifact.sum()),
               'without_compiled_artifact': int((~frame.has_compiled_artifact).sum()),
               'origin_counts': frame.origin.value_counts().to_dict(),
               'manifest_sha256': fingerprint(OUT / 'manifest.csv'),
               'interpretation': 'Repository checkout counts differ from README; do not silently assume 436 compiled targets or treat every helper .hex as a labeled contract.'}
    save_json(OUT / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
