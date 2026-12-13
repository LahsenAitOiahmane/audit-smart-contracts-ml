"""Diagnostic externe CGT : labels manuels SWC-107, seuil du checkpoint figé."""
import concurrent.futures
import hashlib
import io
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import requests
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from scripts_b.inference import parse_input, load_checkpoint, predict_single

REVISION = 'f8cd72cf7fbbfebc809c454667eee271706a4b2b'
BASE = f'https://raw.githubusercontent.com/gsalzer/cgt/{REVISION}/'


def main():
    torch.set_num_threads(4)
    cache = ROOT / '.tools/cgt'
    cache.mkdir(parents=True, exist_ok=True)
    response = requests.get(BASE + 'consolidated.csv', timeout=60)
    response.raise_for_status()
    df = pd.read_csv(io.StringIO(response.text), sep=';')
    df = df[(df.swc == 107) & df.fp_bytecode.notna()].copy()
    # Une seule observation par bytecode ; rejeter les désaccords entre annotations.
    conflicts = df.groupby('fp_bytecode').property_holds.nunique()
    df = df[~df.fp_bytecode.isin(conflicts[conflicts > 1].index)]
    df = df.sort_values(['fp_bytecode', 'dataset', 'id']).drop_duplicates('fp_bytecode')
    sample = pd.concat([group.sample(n=min(64, len(group)), random_state=42)
                        for _, group in df.groupby('property_holds')]).sort_values('fp_bytecode')
    def fetch(row):
        path = cache / f'{row.fp_bytecode}.hex'
        if not path.exists():
            r = requests.get(BASE + f'bytecode/{row.fp_bytecode}.hex', timeout=60)
            r.raise_for_status()
            path.write_text(r.text.strip(), encoding='utf-8')
        value = path.read_text(encoding='utf-8').strip().lower().removeprefix('0x')
        return row, value
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        candidates = list(pool.map(fetch, sample.itertuples(index=False)))
    # Exclure les correspondances exactes avec TOUS les splits internes.
    known_ids = set(pd.read_csv(ROOT / 'data/processed/dataset_v2.csv').id)
    manifest = json.loads((ROOT / '.tools/restoration_manifest.json').read_text(encoding='utf-8'))
    if set(manifest.get('opcode_hashes', {})) != known_ids:
        raise RuntimeError('Restaurer tous les opcodes avant le contrôle des doublons externes.')
    known_ops = set(manifest['opcode_hashes'].values())
    ckpt, model = load_checkpoint(ROOT / 'models/bilstm_reentrance.pt')
    rows, excluded, seen = [], 0, set()
    for row, value in candidates:
        cid = hashlib.sha256(value.encode()).hexdigest()
        tokens = parse_input(value, 'bytecode')
        op_hash = hashlib.sha256(' '.join(tokens).encode()).hexdigest()
        if cid in known_ids or op_hash in known_ops or op_hash in seen:
            excluded += 1
            continue
        seen.add(op_hash)
        result = predict_single(ckpt, model, tokens)
        rows.append({'cgt_bytecode': row.fp_bytecode, 'dataset': row.dataset, 'source_id': row.id,
                     'label_reentrance': int(row.property_holds == 't'),
                     'p_reentrance': result['scores']['reentrance'], 'n_tokens': len(tokens),
                     'unknown_tokens': result['unknown_tokens']})
    pred = pd.DataFrame(rows)
    threshold = ckpt['thresholds']['reentrance']
    y, p = pred.label_reentrance.to_numpy(), pred.p_reentrance.to_numpy()
    result = {'cgt_revision': REVISION, 'source': 'https://github.com/gsalzer/cgt',
              'sampling': 'Au plus 64 bytecodes par label avant exclusions, seed 42',
              'sampled': len(sample), 'excluded_overlap_or_duplicate': excluded, 'evaluated': len(pred),
              'positives': int(y.sum()), 'threshold': threshold,
              'precision': float(precision_score(y, p >= threshold, zero_division=0)),
              'recall': float(recall_score(y, p >= threshold, zero_division=0)),
              'f1': float(f1_score(y, p >= threshold, zero_division=0)),
              'roc_auc': float(roc_auc_score(y, p)), 'confusion_tn_fp_fn_tp': confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel().tolist(),
              'limitations': ['Diagnostic sur échantillon équilibré ; ne mesure pas la prévalence réelle.',
                              'SWC-107 et le groupe Slither incluant reentrancy-benign ne sont pas strictement équivalents.',
                              'Bytecode de création CGT ; changement de distribution possible.',
                              'Correspondances exactes exclues ; familles de clones proches non contrôlées.',
                              'Fusion non évaluée faute de features statiques indépendantes.']}
    pred.to_csv(ROOT / 'predictions/cgt_reentrance_external.csv', index=False)
    (ROOT / 'baselines/cgt_external_metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
