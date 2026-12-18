"""Retrospective comparison of frozen static and SmartBERT decisions on BlockBench."""

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np

from scripts_b.call_graph_features import feature_rows
from scripts_b.external_exposure import exposure_rows


OUT = ROOT / "experiments/blockbench_hf_v1"
REPO = ROOT / ".tools/blockbench"
MODEL = ROOT / "experiments/call_graph_v1/model.joblib"


def metrics(rows, field):
    tp = sum(row["truth"] == 1 and row[field] == 1 for row in rows)
    fp = sum(row["truth"] == 0 and row[field] == 1 for row in rows)
    fn = sum(row["truth"] == 1 and row[field] == 0 for row in rows)
    tn = sum(row["truth"] == 0 and row[field] == 0 for row in rows)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn),
            "f1_descriptive": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            "false_positive_rate": fp / (fp + tn)}


def main():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    with (OUT / "smartbert.csv").open(encoding="utf-8", newline="") as handle:
        smart = {row["id"]: row for row in csv.DictReader(handle)}
    bundle = joblib.load(MODEL)
    assert float(bundle["threshold"]) == 0.45
    rows = []
    for case in manifest["cases"]:
        raw = (REPO / case["source_path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == case["source_sha256"]
        s = smart[case["id"]]
        assert int(s["truth"]) == case["truth"] and s["source_sha256"] == case["source_sha256"]
        vectors = [v for _, v in feature_rows(raw)]
        assert vectors
        static_score = float(np.max(bundle["model"].predict_proba(np.stack(vectors))[:, 1]))
        static = int(static_score >= bundle["threshold"])
        exposed_v2 = int(any(v[16] > 0 for v in vectors))
        exposed_v3 = int(any(flag for _, flag in exposure_rows(raw)))
        sb = int(s["decision"])
        rows.append({"id": case["id"], "truth": case["truth"],
                     "source_sha256": case["source_sha256"], "smartbert": sb,
                     "static_score": round(static_score, 9), "static": static,
                     "exposed_v2": exposed_v2, "exposed_v3": exposed_v3,
                     "smartbert_and_static": sb & static,
                     "smartbert_or_static": sb | static,
                     "smartbert_and_v2": sb & exposed_v2,
                     "smartbert_and_v3": sb & exposed_v3})
    path = OUT / "hybrid_diagnostic.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    columns = ("smartbert", "static", "smartbert_and_static", "smartbert_or_static",
               "smartbert_and_v2", "smartbert_and_v3")
    report = {"status": "post_hoc_diagnostic_on_previously_scored_cohort",
              "model_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
              "threshold": bundle["threshold"],
              "results": {column: metrics(rows, column) for column in columns}}
    (OUT / "hybrid_diagnostic.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
