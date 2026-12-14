"""Restaure uniquement les opcodes des contrats versionnés, sans modifier les splits."""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
import requests
import pyevmasm
from scripts_b.opcodes import opcode_names

ROOT = Path(__file__).resolve().parents[1]
REVISION = '13594107c7afa216cb0c126f38b8ff6548112dcf'


def main():
    tools_dir = ROOT / '.tools'
    tools_dir.mkdir(exist_ok=True)
    expected = pd.read_csv(ROOT / 'data/processed/dataset_v2.csv', dtype={'id': str, 'address': str}).set_index('id')
    output = ROOT / 'data/processed/opcodes_v2'
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'dataset_revision': REVISION, 'files': {}, 'restored': 0, 'opcode_hashes': {}}
    for number in (0, 8):
        path = tools_dir / f'slither_contracts{number}.parquet'
        if not path.exists():
            url = (f'https://huggingface.co/datasets/mwritescode/slither-audited-smart-contracts/'
                   f'resolve/{REVISION}/data/raw/contracts{number}.parquet')
            print(f'Téléchargement {path.name}', flush=True)
            partial = path.with_suffix('.part')
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with partial.open('wb') as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        handle.write(chunk)
            partial.replace(path)
        with path.open('rb') as handle:
            manifest['files'][path.name] = hashlib.file_digest(handle, 'sha256').hexdigest()
        frame = pd.read_parquet(path, columns=['bytecode'])
        for value in frame['bytecode']:
            value = (value or '').strip().lower().removeprefix('0x')
            cid = hashlib.sha256(value.encode()).hexdigest()
            if cid not in expected.index:
                continue
            tokens = opcode_names(bytes.fromhex(value))
            if len(tokens) != int(expected.loc[cid, 'n_tokens']):
                raise ValueError(f'Nombre de tokens incompatible pour {cid}')
            manifest['opcode_hashes'][cid] = hashlib.sha256(' '.join(tokens).encode()).hexdigest()
            (output / f'{cid}.txt').write_text(' '.join(tokens), encoding='utf-8')
    missing = [cid for cid in expected.index if not (output / f'{cid}.txt').exists()]
    if missing:
        raise ValueError(f'{len(missing)} séquences absentes : restauration incomplète')
    manifest['restored'] = len(expected)
    (tools_dir / 'restoration_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'{len(expected)} séquences disponibles. Splits et résultats conservés.')


if __name__ == '__main__':
    main()
