"""Diagnose the frozen CGT cohort and evaluate one internal-only alternative.

The external labels are used for reporting, never for fitting or threshold choice.
"""
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from scripts_b.csv_io import read_contract_csv
from scripts_b.protocols import binary_metrics, fingerprint, save_json, threshold_on_calibration


def profile(frame, documents):
    lengths = np.array([len(documents[cid].split()) for cid in frame.id])
    first_call = np.array(['CALL' in documents[cid].split()[:256] for cid in frame.id])
    return {'n': len(frame), 'positives': int(frame.label_reentrance.sum()),
            'prevalence': float(frame.label_reentrance.mean()),
            'median_opcodes': float(np.median(lengths)),
            'fraction_longer_than_256': float(np.mean(lengths > 256)),
            'fraction_call_in_first_256': float(first_call.mean())}


def main():
    root = ROOT / 'experiments/validation_v4'
    out = ROOT / 'experiments/external_shift_v5'
    out.mkdir(parents=True, exist_ok=True)
    train = read_contract_csv(root / 'splits/train.csv')
    cal = read_contract_csv(root / 'splits/calibration.csv')
    test = read_contract_csv(root / 'splits/test.csv')
    ext = read_contract_csv(root / 'external/cohort.csv')
    old = read_contract_csv(root / 'external/predictions.csv')
    assert ext.id.tolist() == old.id.tolist()
    with gzip.open(ROOT / '.tools/validation_v4/corpus.json.gz', 'rt', encoding='utf-8') as stream:
        internal = json.load(stream)
    with gzip.open(ROOT / '.tools/validation_v4/external_corpus.json.gz', 'rt', encoding='utf-8') as stream:
        external = json.load(stream)

    # Fixed before looking at candidate external predictions: full-code TF-IDF
    # opcode 1-2 grams, balanced linear classifier, internal calibration only.
    model = make_pipeline(
        TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                        ngram_range=(1, 2), max_features=6000, min_df=3,
                        sublinear_tf=True, dtype=np.float32),
        LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000,
                           random_state=42),
    )
    model.fit([internal[cid] for cid in train.id], train.label_reentrance)
    pcal = model.predict_proba([internal[cid] for cid in cal.id])[:, 1]
    threshold = threshold_on_calibration(cal.label_reentrance, pcal)
    pint = model.predict_proba([internal[cid] for cid in test.id])[:, 1]
    pext = model.predict_proba([external[cid] for cid in ext.id])[:, 1]

    lengths = np.array([len(external[cid].split()) for cid in ext.id])
    bins = pd.qcut(lengths, 4, duplicates='drop')
    existing = json.loads((root / 'external/evaluation.json').read_text(encoding='utf-8'))
    by_length = []
    for interval in bins.categories:
        mask = np.asarray(bins == interval)
        item = {'opcode_length_range': str(interval), 'n': int(mask.sum()),
                'positives': int(ext.label_reentrance.to_numpy()[mask].sum())}
        for name, scores, cut in [
            ('xgboost', old.p_xgboost.to_numpy(), existing['results']['xgboost']['threshold']),
            ('tfidf_logistic', pext, threshold),
        ]:
            item[name] = binary_metrics(ext.label_reentrance.to_numpy()[mask], scores[mask], cut)
        by_length.append(item)

    by_source = []
    for source, indices in ext.groupby('dataset').indices.items():
        if len(indices) < 10:
            continue
        labels = ext.label_reentrance.to_numpy()[indices]
        by_source.append({'source': source, 'n': len(indices), 'positives': int(labels.sum()),
                          'xgboost_auc': float(roc_auc_score(labels, old.p_xgboost.to_numpy()[indices]))
                          if len(np.unique(labels)) == 2 else None})

    predictions = ext[['id', 'group', 'label_reentrance']].copy()
    predictions['p_tfidf_logistic'] = pext
    predictions.to_csv(out / 'predictions.csv', index=False, lineterminator='\n')
    result = {
        'base_protocol_sha256': fingerprint(root / 'protocol.json'),
        'external_cohort_sha256': fingerprint(root / 'external/cohort.csv'),
        'candidate': 'fixed full-code TF-IDF opcode 1-2 grams + balanced logistic regression',
        'selection': 'single prespecified candidate; no external fit or threshold tuning',
        'threshold': threshold,
        'train_profile': profile(train, internal),
        'external_profile': profile(ext, external),
        'internal_test': binary_metrics(test.label_reentrance, pint, threshold),
        'external': binary_metrics(ext.label_reentrance, pext, threshold),
        'existing_xgboost_external': existing['results']['xgboost'],
        'external_by_length': by_length,
        'external_by_source': by_source,
        'limitations': [
            'External cohort was inspected in prior work, so this is exploratory.',
            'Internal Slither labels and CGT weakness assessments are not identical.',
            'Deployment bytecode does not isolate runtime code or vulnerable function.',
            'No production reliability claim follows from this benchmark.',
        ],
    }
    save_json(out / 'diagnosis.json', result)
    print(json.dumps({key: result[key] for key in
                      ['train_profile', 'external_profile', 'threshold', 'internal_test', 'external']},
                     indent=2))


if __name__ == '__main__':
    main()
