"""Recompute paired RSD metrics for local classifiers and simple fusions."""

import csv
import json
import statistics
from pathlib import Path

from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/hf_specialists_v1"


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    indexed = {row["case"]: row for row in rows}
    assert len(rows) == len(indexed) == 143, path
    return indexed


def metrics(truth, pred, score=None):
    tp = sum(t == p == 1 for t, p in zip(truth, pred))
    fp = sum(t == 0 and p == 1 for t, p in zip(truth, pred))
    fn = sum(t == 1 and p == 0 for t, p in zip(truth, pred))
    tn = sum(t == p == 0 for t, p in zip(truth, pred))
    result = {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn) if tp + fn else 0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
    }
    if score is not None:
        result["roc_auc"] = roc_auc_score(truth, score)
        result["average_precision"] = average_precision_score(truth, score)
    return result


def main():
    smart = read(OUT / "smartbert_all.csv")
    trust = read(OUT / "trustchain_all.csv")
    nvidia = read(ROOT / "experiments/nvidia_llm_pilot_v1/predictions_rsd_all_decision8b.csv")
    names = sorted(smart)
    assert set(names) == set(trust) == set(nvidia)
    for name in names:
        a, b, c = smart[name], trust[name], nvidia[name]
        assert a["status"] == b["status"] == c["status"] == "ok"
        assert a["truth"] == b["truth"] == c["truth"]
        assert a["source_sha256"] == b["source_sha256"] == c["source_sha256"]
    truth = [int(smart[n]["truth"]) for n in names]
    s = [int(smart[n]["decision"]) for n in names]
    t = [int(trust[n]["decision"]) for n in names]
    n = [int(nvidia[x]["prediction"] == "vulnerable") for x in names]
    report = {
        "dataset": "RSD, pinned d7c9496121931cff7c55b2047d18fb048fefe2cb",
        "sample_count": len(names),
        "positive_count": sum(truth),
        "negative_count": len(names) - sum(truth),
        "models": {
            "smartbert": metrics(truth, s, [float(smart[x]["score_reentrancy"]) for x in names]),
            "trustchain": metrics(truth, t, [float(trust[x]["score_reentrancy"]) for x in names]),
            "decision8b_archived": metrics(truth, n, [float(nvidia[x]["score"]) for x in names]),
        },
        "fusions": {
            "smartbert_and_trustchain": metrics(truth, [a & b for a, b in zip(s, t)]),
            "smartbert_or_trustchain": metrics(truth, [a | b for a, b in zip(s, t)]),
            "smartbert_and_decision8b": metrics(truth, [a & b for a, b in zip(s, n)]),
            "smartbert_or_decision8b": metrics(truth, [a | b for a, b in zip(s, n)]),
            "three_model_majority": metrics(truth, [int(a + b + c >= 2) for a, b, c in zip(s, t, n)]),
        },
        "runtime": {
            model: {
                "median_latency_s": statistics.median(float(rows[x]["latency_s"]) for x in names),
                "max_process_rss_mb": max(float(rows[x]["rss_mb"]) for x in names),
            }
            for model, rows in (("smartbert", smart), ("trustchain", trust))
        },
        "limitation": "Retrospective paired benchmark: RSD was previously inspected in this project. No fusion was trained or validated prospectively.",
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
