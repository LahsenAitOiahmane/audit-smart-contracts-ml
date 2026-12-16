"""Post-hoc leave-one-origin-out ranking check on development sources only."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import features

OUT = ROOT / 'experiments/mixed_source_v1'


def main():
    inventory = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))
    roles_path = OUT / 'roles.csv'
    if fingerprint(roles_path) != inventory['roles_sha256']:
        raise ValueError('Development roles changed')
    roles = pd.read_csv(roles_path)
    x = np.stack([features((ROOT / path).read_text(encoding='utf-8', errors='replace'))
                  for path in roles.source_path])
    y = roles.label_reentrance.to_numpy(dtype=int)
    results = {}
    for origin in sorted(roles.origin.unique()):
        train = np.flatnonzero(roles.origin.to_numpy() != origin)
        test = np.flatnonzero(roles.origin.to_numpy() == origin)
        if len(set(y[train])) != 2 or len(set(y[test])) != 2:
            raise ValueError(f'One-class origin split: {origin}')
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1, class_weight='balanced', max_iter=2000, random_state=42))
        model.fit(x[train], y[train])
        scores = model.predict_proba(x[test])[:, 1]
        results[origin] = {'train_n': len(train), 'test_n': len(test),
                           'test_positives': int(y[test].sum()),
                           'roc_auc': float(roc_auc_score(y[test], scores)),
                           'score_median_positive': float(np.median(scores[y[test] == 1])),
                           'score_median_safe': float(np.median(scores[y[test] == 0]))}
    report = {'roles_sha256': fingerprint(roles_path), 'results': results,
              'interpretation': 'Post-hoc development-only diagnostic. No threshold selection or external test labels used; small positive counts in some origins yield unstable AUC.'}
    save_json(OUT / 'origin_transfer.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
