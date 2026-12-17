"""Post-hoc check whether the held-out gain is mainly a threshold change."""
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score

from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import features

METRICS = importlib.import_module('scripts.39_train_scrubd_functions').metrics
OUT = ROOT / 'experiments/salzano_transfer_v1'


def main():
    held = OUT / 'predictions.csv'
    results = json.loads((OUT / 'results.json').read_text(encoding='utf-8'))
    if fingerprint(held) != results['predictions_sha256']:
        raise ValueError('Held-out predictions changed')
    baseline = joblib.load(ROOT / 'experiments/mixed_source_v1/model.joblib')
    manual = pd.read_csv(OUT / 'manual_development.csv').fillna({'prior_matches': ''})
    # Exclude sources that closely match the baseline's old development set.
    manual = manual[manual.prior_matches == ''].copy()
    x = np.stack([features((ROOT / path).read_text(encoding='utf-8', errors='replace'))
                  for path in manual.source_path])
    y = manual.label_reentrance.to_numpy(dtype=int)
    scores = baseline['model'].predict_proba(x)[:, 1]
    choices = []
    for threshold in np.round(np.arange(.10, .901, .05), 2):
        decision = scores >= threshold
        choices.append((balanced_accuracy_score(y, decision),
                        f1_score(y, decision, zero_division=0),
                        -abs(threshold - .5), float(threshold)))
    cal_ba, cal_f1, _, threshold = max(choices)
    frame = pd.read_csv(held)
    labels = frame.label_reentrance.to_numpy(dtype=int)
    decisions = (frame.baseline_score.to_numpy() >= threshold).astype(int)
    report = {
        'predictions_sha256': fingerprint(held),
        'manual_nonclone_n': len(manual), 'manual_nonclone_positives': int(y.sum()),
        'baseline_manual_threshold': threshold,
        'baseline_manual_calibration_balanced_accuracy': float(cal_ba),
        'baseline_manual_calibration_f1': float(cal_f1),
        'baseline_rethresholded': METRICS(labels, decisions),
        'baseline_average_precision': float(average_precision_score(labels, frame.baseline_score)),
        'candidate_average_precision': float(average_precision_score(labels, frame.candidate_score)),
        'candidate_only_extra_true_positives': int(((labels == 1) &
                                                     (frame.baseline_decision == 0) &
                                                     (frame.candidate_decision == 1)).sum()),
        'candidate_only_extra_false_positives': int(((labels == 0) &
                                                      (frame.baseline_decision == 0) &
                                                      (frame.candidate_decision == 1)).sum()),
        'interpretation': 'Post-hoc analysis after held-out scoring, not an independent candidate or a new model-selection result. Only manual development without baseline near clones chooses the alternative threshold.'
    }
    save_json(OUT / 'threshold_diagnostic.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
