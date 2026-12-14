"""Select on SCRUBD/SD only, then evaluate once on held-out SCRUBD/CD."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import features

OUT = ROOT / 'experiments/scrubd_functions_v1'
SOURCE = ROOT / '.tools/scrubd'


def load_cohort(kind):
    cohort = pd.read_csv(OUT / f'{kind.lower()}_cohort.csv', dtype={'id': str, 'source_file': str})
    data_dir = SOURCE / f'SCRUBD-{kind}' / 'data/solidity_codes'
    texts, vectors = [], []
    for filename, group in cohort.groupby('source_file', sort=False):
        source = (data_dir / filename).read_bytes()
        source_hash = hashlib.sha256(source).hexdigest()
        functions = {(fn.contract, fn.name, fn.start_line): fn for fn in extract_functions(source)}
        for index, row in group.iterrows():
            if source_hash != row.source_sha256:
                raise ValueError(f'Source changed: {filename}')
            fn = functions.get((row.contract, row['function'], int(row.start_line)))
            if fn is None or hashlib.sha256(fn.code.encode()).hexdigest() != row.function_sha256:
                raise ValueError(f'Function changed: {row.id}')
            text = fn.state_declarations + '\n' + fn.code
            texts.append((index, text))
            vectors.append((index, features(text)))
    return (cohort, [value for _, value in sorted(texts)],
            np.stack([value for _, value in sorted(vectors)]))


def model_for(name):
    clf = LogisticRegression(C=1, class_weight='balanced', max_iter=2000, random_state=42)
    if name == 'structural':
        return make_pipeline(StandardScaler(), clf)
    if name == 'character_tfidf':
        return make_pipeline(TfidfVectorizer(analyzer='char', ngram_range=(3, 5),
                                             min_df=2, max_features=20000,
                                             sublinear_tf=True), clf)
    raise ValueError(name)


def selection(sd, texts, vectors):
    y = sd.label_reentrance.to_numpy(dtype=int)
    groups = sd.source_file.to_numpy()
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)
    candidates = []
    for name in ('structural', 'character_tfidf'):
        data = vectors if name == 'structural' else np.asarray(texts)
        probabilities = np.full(len(y), np.nan)
        for train, validation in splitter.split(data, y, groups):
            model = model_for(name)
            model.fit(data[train], y[train])
            probabilities[validation] = model.predict_proba(data[validation])[:, 1]
        if not np.isfinite(probabilities).all():
            raise ValueError('Incomplete development cross-validation')
        thresholds = np.round(np.arange(.10, .901, .05), 2)
        choices = []
        for threshold in thresholds:
            decision = probabilities >= threshold
            ba = balanced_accuracy_score(y, decision)
            f1 = f1_score(y, decision, zero_division=0)
            choices.append((ba, f1, -abs(threshold - .5), float(threshold)))
        ba, f1, _, threshold = max(choices)
        candidates.append({'name': name, 'threshold': threshold,
                           'sd_oof_balanced_accuracy': float(ba), 'sd_oof_f1': float(f1)})
    winner = max(candidates, key=lambda item:
                 (item['sd_oof_balanced_accuracy'], item['sd_oof_f1'],
                  -abs(item['threshold'] - .5)))
    return candidates, winner


def metrics(y, decision):
    tn, fp, fn, tp = confusion_matrix(y, decision, labels=[0, 1]).ravel()
    return {'n': len(y), 'positives': int(sum(y)), 'true_negative': int(tn),
            'false_positive': int(fp), 'false_negative': int(fn), 'true_positive': int(tp),
            'precision': float(precision_score(y, decision, zero_division=0)),
            'recall': float(recall_score(y, decision, zero_division=0)),
            'f1': float(f1_score(y, decision, zero_division=0)),
            'balanced_accuracy': float(balanced_accuracy_score(y, decision)),
            'matthews_corrcoef': float(matthews_corrcoef(y, decision))}


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    revision = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != protocol['source_revision']:
        raise ValueError('SCRUBD revision differs from frozen protocol')
    inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    for kind in ('SD', 'CD'):
        for field, suffix in (('cohort_sha256', 'cohort'), ('exclusions_sha256', 'exclusions')):
            if fingerprint(OUT / f'{kind.lower()}_{suffix}.csv') != inventory[kind][field]:
                raise ValueError(f'{kind} inventory changed')
    sd, sd_texts, sd_vectors = load_cohort('SD')
    candidates, winner = selection(sd, sd_texts, sd_vectors)
    print('Development-only selection:', json.dumps({'candidates': candidates, 'selected': winner}))
    model = model_for(winner['name'])
    train_data = sd_vectors if winner['name'] == 'structural' else sd_texts
    model.fit(train_data, sd.label_reentrance.to_numpy(dtype=int))
    cd, cd_texts, cd_vectors = load_cohort('CD')
    overlap = set(sd.function_sha256) & set(cd.function_sha256)
    if overlap:
        raise ValueError(f'Exact SD/CD function overlap: {len(overlap)}')
    test_data = cd_vectors if winner['name'] == 'structural' else cd_texts
    probabilities = model.predict_proba(test_data)[:, 1]
    decision = probabilities >= winner['threshold']
    rule = cd_vectors[:, 8] > 0
    y = cd.label_reentrance.to_numpy(dtype=int)
    predictions = cd[['id', 'source_file', 'label_reentrance', 'function_sha256']].copy()
    predictions['probability'] = probabilities
    predictions['selected_model'] = decision.astype(int)
    predictions['lexical_mapping_rule'] = rule.astype(int)
    predictions.to_csv(OUT / 'cd_predictions.csv', index=False, lineterminator='\n', float_format='%.10f')
    results = {name: metrics(y, values) for name, values in
               (('selected_model', decision), ('lexical_mapping_rule', rule),
                ('all_positive', np.ones(len(y), dtype=int)))}
    rng = np.random.default_rng(42)
    clusters = [np.flatnonzero(cd.source_file.to_numpy() == name)
                for name in sorted(cd.source_file.unique())]
    intervals = []
    for _ in range(1000):
        sample = np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))])
        intervals.append(balanced_accuracy_score(y[sample], decision[sample]))
    results['selected_model']['contract_bootstrap_balanced_accuracy_95'] = np.quantile(
        intervals, [.025, .975]).tolist()
    selected = results['selected_model']
    gate = (selected['precision'] >= .60 and selected['recall'] >= .60 and
            selected['balanced_accuracy'] > .60 and
            selected['contract_bootstrap_balanced_accuracy_95'][0] > .50)
    joblib.dump({'model': model, 'name': winner['name'], 'threshold': winner['threshold']},
                OUT / 'model.joblib')
    report = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'inventory_sha256': fingerprint(OUT / 'inventory.json'),
              'predictions_sha256': fingerprint(OUT / 'cd_predictions.csv'),
              'source_revision': revision, 'development_n': len(sd), 'heldout_n': len(cd),
              'selected': winner, 'development_candidates': candidates,
              'exact_function_overlap': 0, 'results': results, 'promotion_gate_passed': gate,
              'limitations': protocol['limitations']}
    save_json(OUT / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
