"""Cache local des opcodes : conserve exactement le décodage historique pyevmasm."""
import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import pandas as pd
from scripts_b.csv_io import read_contract_csv
from scripts_b.opcodes import opcode_names

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def corpus():
    cache=ROOT/'.tools/opcodes_v2.json.gz'
    expected=read_contract_csv(ROOT/'data/processed/dataset_v2.csv').set_index('id')
    if cache.exists():
        with gzip.open(cache,'rt',encoding='utf-8') as stream: result=json.load(stream)
        if set(result)==set(expected.index): return result
        raise ValueError('Cache de corpus incompatible avec le dataset versionné')
    result={}
    for number in [0,8]:
        frame=pd.read_parquet(ROOT/f'.tools/slither_contracts{number}.parquet',columns=['bytecode'])
        for value in frame.bytecode:
            value=(value or '').strip().lower().removeprefix('0x')
            cid=hashlib.sha256(value.encode()).hexdigest()
            if cid in expected.index:
                tokens=opcode_names(bytes.fromhex(value))
                if len(tokens)!=int(expected.loc[cid,'n_tokens']):raise ValueError(cid)
                result[cid]=' '.join(tokens)
    if set(result)!=set(expected.index):raise ValueError('Corpus incomplet')
    with gzip.open(cache,'wt',encoding='utf-8',compresslevel=1) as stream:json.dump(result,stream)
    return result


def documents(frame):
    data=corpus()
    return [data[cid] for cid in frame.id]
