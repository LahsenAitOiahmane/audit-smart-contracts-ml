"""Replay frozen whole-source model on clone-audited external cohorts."""
import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts_b.clones import CloneIndex, shingles
from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import features, remove_comments

BASE = importlib.import_module('scripts.39_train_scrubd_functions')
OUT = ROOT / 'experiments/source_model_transfer_v1'
MODEL = ROOT / 'experiments/foscari_source_v1/model.joblib'
ROLES = ROOT / 'experiments/foscari_source_v1/roles.csv'
CGT = ROOT / 'experiments/cgt_real_transfer_v1/clean_manifest.csv'
EXTERNAL = ROOT / 'experiments/source_transfer_v1/cohort.csv'
FOSCARI = ROOT / '.tools/foscari'
CGT_SOURCE = ROOT / '.tools/cgt_upstream'


def tokens(raw):
    text = raw.decode('utf-8', 'replace')
    return re.findall(r'[A-Za-z_]\w*|\d+|[^\s]', remove_comments(text))


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    for path, key in ((MODEL, 'model_sha256'), (ROLES, 'model_roles_sha256'),
                      (CGT, 'cgt_manifest_sha256'), (EXTERNAL, 'external_cohort_sha256')):
        if fingerprint(path) != protocol[key]:
            raise ValueError(f'Frozen input changed: {path}')
    for path, key in ((FOSCARI, 'foscari_revision'), (CGT_SOURCE, 'cgt_revision')):
        current = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
        if current != protocol[key]:
            raise ValueError(f'Source revision changed: {path}')
    artifact = joblib.load(MODEL)
    if float(artifact['threshold']) != 0.57:
        raise ValueError('Unexpected model threshold')
    roles = pd.read_csv(ROLES, dtype={'id': str})
    development = roles[roles.cohort == 'aggregated']
    index = CloneIndex()
    for row in development.sort_values('id').itertuples(index=False):
        path = FOSCARI / 'benchmarks/aggregated-benchmark/src' / (row.id.removeprefix('agg/') + '.sol')
        index.insert(row.id, shingles(tokens(path.read_bytes())))
    cgt = pd.read_csv(CGT, dtype={'fp_sol': str})
    audit = []
    retained = []
    for row in cgt.itertuples(index=False):
        path = CGT_SOURCE / 'source' / (row.fp_sol + '.sol')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.source_sha256:
            raise ValueError(f'CGT source changed: {row.fp_sol}')
        matches, _, _ = index.matches(shingles(tokens(raw)))
        audit.append({'fp_sol': row.fp_sol, 'label_reentrance': int(row.label_reentrance),
                      'near_development': int(bool(matches)), 'match_count': len(matches)})
        if not matches:
            retained.append((row.fp_sol, int(row.label_reentrance), raw))
    pd.DataFrame(audit).sort_values('fp_sol').to_csv(OUT / 'cgt_clone_audit.csv', index=False, lineterminator='\n')
    gate = pd.read_csv(ROOT / 'experiments/call_graph_gate_v2/predictions.csv', dtype={'id': str})
    gate_lookup = gate.set_index(['dataset', 'id'])
    cgt_gate = pd.read_csv(ROOT / 'experiments/cgt_real_transfer_v1/predictions.csv', dtype={'fp_sol': str})
    cgt_lookup = cgt_gate.set_index('fp_sol')
    predictions = []

    def score(dataset, cid, label, raw, gate_decision):
        probability = float(artifact['model'].predict_proba(features(raw.decode('utf-8', 'replace'))[None, :])[0, 1])
        predictions.append({'dataset': dataset, 'id': cid, 'label_reentrance': int(label),
                            'score': probability, 'decision': int(probability >= artifact['threshold']),
                            'gate_v2_decision': int(gate_decision)})

    for cid, label, raw in retained:
        old = cgt_lookup.loc[cid]
        if int(old.label_reentrance) != label:
            raise ValueError(f'CGT label mismatch: {cid}')
        score('cgt_real', cid, label, raw, old.gate_v2_decision)
    external = pd.read_csv(EXTERNAL, dtype={'id': str})
    for row in external.itertuples(index=False):
        path = ((ROOT / '.tools/fuerst' / row.id) if row.dataset == 'fuerst' else
                FOSCARI / 'benchmarks/RSD/src' / (row.id.removeprefix('rsd/') + '.sol'))
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row.source_sha256:
            raise ValueError(f'External source changed: {row.id}')
        old = gate_lookup.loc[(row.dataset, row.id)]
        if int(old.label_reentrance) != int(row.label_reentrance):
            raise ValueError(f'External label mismatch: {row.id}')
        score(row.dataset, row.id, row.label_reentrance, raw, old.decision)
    frame = pd.DataFrame(predictions).sort_values(['dataset', 'id'])
    frame.to_csv(OUT / 'predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {}
    for dataset, group in frame.groupby('dataset'):
        y = group.label_reentrance.to_numpy(dtype=int)
        results[dataset] = {'source_model': BASE.metrics(y, group.decision.to_numpy(dtype=int)),
                            'source_model_auc': float(roc_auc_score(y, group.score)),
                            'gate_v2': BASE.metrics(y, group.gate_v2_decision.to_numpy(dtype=int))}
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'cgt_clone_audit_sha256': fingerprint(OUT / 'cgt_clone_audit.csv'),
              'cgt_near_development_excluded': int(sum(row['near_development'] for row in audit)),
              'cgt_retained': len(retained), 'predictions_sha256': fingerprint(OUT / 'predictions.csv'),
              'results': results, 'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
