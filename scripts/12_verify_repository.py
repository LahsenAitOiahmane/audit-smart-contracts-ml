"""Audit des splits, prédictions et métriques existants ; aucun réentraînement."""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def validate_predictions(pred, split, columns):
    if not columns:
        raise ValueError('Aucune colonne de probabilité')
    if pred['id'].duplicated().any() or pred['id'].isna().any():
        raise ValueError('Identifiants dupliqués ou absents')
    if pred['id'].tolist() != split['id'].tolist():
        raise ValueError('Identifiants ou ordre incompatibles')
    p = pred[columns].to_numpy(dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Probabilités invalides')
    times = pred['temps_inference_s'].to_numpy(dtype=float)
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError('Temps invalides')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='docs/verification_results.json')
    args = parser.parse_args()
    splits = {n: pd.read_csv(ROOT / f'data/splits/{n}.csv', dtype={'id': str, 'address': str}) for n in ('train', 'val', 'test')}
    all_rows = pd.concat(splits.values())
    assert not all_rows['id'].duplicated().any(), 'Chevauchement des splits'
    dataset = pd.read_csv(ROOT / 'data/processed/dataset_v2.csv', dtype={'id': str, 'address': str})
    assert set(all_rows.id) == set(dataset.id)
    labels = ['label_reentrance', 'label_arithm', 'label_unchecked', 'label_access_control']
    assert (all_rows.label_binaire.to_numpy() == all_rows[labels].max(axis=1).to_numpy()).all()
    indexed = dataset.set_index('id')
    for split in splits.values():
        assert np.array_equal(split[labels].to_numpy(), indexed.loc[split.id, labels].to_numpy())
    checked = []
    for path in sorted((ROOT / 'predictions').glob('*.csv')):
        if not path.stem.endswith(('_test', '_val')):
            continue  # Les évaluations externes ont leur propre corpus de référence.
        split_name = 'val' if path.stem.endswith('_val') else 'test'
        pred = pd.read_csv(path, dtype={'id': str, 'address': str})
        validate_predictions(pred, splits[split_name], [c for c in pred if c.startswith('p_')])
        checked.append(path.name)
    # Seuils publiés, choisis sur validation ; aucune optimisation sur test.
    summary = json.loads((ROOT / 'baselines/summary.json').read_text(encoding='utf-8'))
    binary = json.loads((ROOT / 'baselines/bilstm_reentrance_metrics.json').read_text(encoding='utf-8'))
    hybrid = json.loads((ROOT / 'baselines/hybrid_summary.json').read_text(encoding='utf-8'))
    specs = [
        ('bilstm', 'predictions/bilstm_test.csv', binary['thresholds']['reentrance'], binary['test']['f1']),
        ('xgboost', 'predictions/xgboost_reentrance_test.csv', summary['targets']['reentrance']['models']['xgboost']['seuil'], summary['targets']['reentrance']['models']['xgboost']['test_f1']),
        ('hybrid', 'predictions/hybrid_test.csv', hybrid['threshold_predictions_exportees'], next(r['f1'] for r in hybrid['variantes'] if r['variante'] == 'hybride_hors_reentrance' and r['split'] == 'test')),
    ]
    y = splits['test'].label_reentrance.to_numpy()
    rows = []
    for name, filename, threshold, expected_f1 in specs:
        p = pd.read_csv(ROOT / filename, dtype={'id': str, 'address': str}).p_reentrance.to_numpy()
        decision = p >= threshold
        f1 = float(f1_score(y, decision))
        assert abs(f1 - expected_f1) < 0.001, f'Métrique incohérente : {name}'
        rng = np.random.default_rng(42)
        bootstrap = []
        for _ in range(1000):
            indices = rng.integers(0, len(y), len(y))
            bootstrap.append(f1_score(y[indices], decision[indices], zero_division=0))
        rows.append({'model': name, 'threshold': threshold, 'f1': f1,
                     'f1_bootstrap_95': np.quantile(bootstrap, [.025, .975]).tolist(),
                     'precision': float(precision_score(y, decision)), 'recall': float(recall_score(y, decision)),
                     'accuracy': float(accuracy_score(y, decision)), 'roc_auc': float(roc_auc_score(y, p)),
                     'average_precision': float(average_precision_score(y, p))})
    missing = sum(not (ROOT / p).exists() for p in all_rows.opcodes_path)
    result = {'baseline_commit': '252466a', 'python': platform.python_version(),
              'split_counts': {n: len(df) for n, df in splits.items()}, 'prediction_files_checked': checked,
              'missing_opcode_files': missing, 'results': rows,
              'limitations': ['Bootstrap par contrat : ne corrige ni les clones proches ni les labels Slither.',
                              'Métriques recalculées sur CSV existants ; ne constituent pas un nouvel entraînement.',
                              'Ces scores internes ne remplacent pas une validation indépendante ni une reproduction fidèle Op2Vec.']}
    (ROOT / args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
